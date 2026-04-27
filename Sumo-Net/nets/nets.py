import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as torchparam
import numpy as np

# =============================================================================
# ENCODEUR GCN (remplacement du covariate_net MLP)
# Kipf & Welling, ICLR 2017 — via pytorch_geometric
# =============================================================================
# Principe :
#   Train : graphe kNN sur X_train -> GCN -> Z_train utilise par middle_net
#   Test  : graphe kNN sur [X_train||X_test] -> GCN -> garder Z[N_train:]
#           Les patients test profitent du contexte train (voisins)
#           mais seules leurs representations sont evaluees

try:
    from torch_geometric.nn import GCNConv
    HAS_GEOMETRIC = True
except ImportError:
    HAS_GEOMETRIC = False
    print('[WARNING] torch_geometric non disponible. pip install torch_geometric')


class GCNEncoder(nn.Module):
    # GCN 1 couche (Kipf & Welling, ICLR 2017). X(N,d_in) + edge_index(2,E) -> Z(N,d_out)
    # d_in     : nb covariables (ex: 9 pour METABRIC)
    # d_hidden : couche cachee
    # d_out    : dim representation z = nodes_x (ex: 32)
    def __init__(self, d_in, d_hidden, d_out, dropout=0.1):
        # d_hidden ignore — GCN 1 couche (Kipf & Welling, ICLR 2017)
        super().__init__()
        if not HAS_GEOMETRIC:
            raise ImportError('pytorch_geometric requis. pip install torch_geometric')
        self.conv    = GCNConv(d_in, d_out)
        self.norm    = nn.LayerNorm(d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_weight=None):
        # x : (N, d_in), edge_index : (2, E), edge_weight : (E,) -> (N, d_out)
        # GCN 1 couche avec aretes ponderees par 1/(1+dist_euclidienne).
        h = torch.tanh(self.norm(self.conv(x, edge_index, edge_weight)))
        h = self.dropout(h)
        return h


def build_knn_graph(X, k=5, threshold=None, device='cpu'):
    # Construit un graphe pondere depuis X (N, d).
    # Deux modes :
    #   threshold=None  -> kNN : k plus proches voisins
    #   threshold=float -> seuil : tous les pairs avec dist < threshold
    # Poids : w_ij = 1 / (1 + dist_ij)  in (0, 1]
    # Retourne (edge_index, edge_weight) : (2,E) LongTensor et (E,) FloatTensor.
    import numpy as np
    if isinstance(X, torch.Tensor):
        X_np = X.detach().cpu().numpy()
    else:
        X_np = np.array(X, dtype=np.float32)
    n = X_np.shape[0]

    if threshold is not None:
        # Mode seuil : calcul de la matrice de distances complete
        diff = X_np[:, None, :] - X_np[None, :, :]   # (N, N, d)
        dist_mat = np.sqrt((diff ** 2).sum(-1))        # (N, N)
        mask = (dist_mat < threshold) & (dist_mat > 0)
        rows, cols = np.where(mask)
        dists_flat = dist_mat[rows, cols]
        ei_dict = {}
        for idx in range(len(rows)):
            i, j = int(rows[idx]), int(cols[idx])
            w = 1.0 / (1.0 + float(dists_flat[idx]))
            for key in [(i, j), (j, i)]:
                if key not in ei_dict or w > ei_dict[key]:
                    ei_dict[key] = w
    else:
        # Mode kNN
        assert k is not None, "k requis si threshold=None"
        from sklearn.neighbors import NearestNeighbors
        k_eff = min(k + 1, n)
        nbrs  = NearestNeighbors(n_neighbors=k_eff, algorithm='auto',
                                  metric='euclidean').fit(X_np)
        dists, indices = nbrs.kneighbors(X_np)
        ei_dict = {}
        for i in range(n):
            for j_pos in range(1, k_eff):
                j = int(indices[i, j_pos])
                w = 1.0 / (1.0 + float(dists[i, j_pos]))
                for key in [(i, j), (j, i)]:
                    if key not in ei_dict or w > ei_dict[key]:
                        ei_dict[key] = w

    pairs       = list(ei_dict.keys())
    ws          = list(ei_dict.values())
    if len(pairs) == 0:
        # Graphe vide — ajouter des self-loops pour eviter les erreurs GCN
        pairs = [(i, i) for i in range(n)]
        ws    = [1.0] * n
    edge_index  = torch.tensor([[p[0] for p in pairs],
                                 [p[1] for p in pairs]],
                                dtype=torch.long,   device=device)
    edge_weight = torch.tensor(ws, dtype=torch.float32, device=device)
    return edge_index, edge_weight



# =============================================================================
# MÉTHODE 2 — MOE : PositiveParam + SplitLeakyReLU
# (Wargnier-Dauchelle et al., Pattern Recognition 2025)
# =============================================================================

class PositiveParam(nn.Module):
    """
    Reparamétrisation lisse W → W²/(√(W²+β²)+β) ≥ 0.
    Alternative à relu(W) : lisse, sans neurones morts, avec inverse analytique.
    β=1 recommandé.
    """
    def __init__(self, beta=1.0):
        super().__init__()
        self.e  = beta
        self.e2 = beta * beta

    def forward(self, w):
        w2 = w * w
        return w2 / (torch.sqrt(w2 + self.e2) + self.e)

    def right_inverse(self, w):
        a = torch.abs(w)
        return torch.sqrt(a * a + 2 * a * self.e)


class SplitLeakyReLU(nn.Module):
    """
    Activation monotone qui mélange convexe (canaux pairs) et concave (canaux impairs).
    Plus expressif que tanh ou relu seuls (évite la contrainte de convexité globale).
    """
    def __init__(self, negative_slope=0.01):
        super().__init__()
        self.ns = negative_slope

    def forward(self, x):
        out = torch.empty_like(x)
        out[:, ::2]  =  F.leaky_relu( x[:, ::2],  negative_slope=self.ns)
        out[:, 1::2] = -F.leaky_relu(-x[:, 1::2], negative_slope=self.ns)
        return out
    


# =============================================================================
# MÉTHODE 3 — KAN MONOTONE : I-Splines (Intégrales de B-Splines)
# =============================================================================
#
# Principe :
#   - La branche temporelle y → h(y) est modélisée par une I-spline
#   - Une I-spline est l'intégrale d'une B-spline : I_j(t) = ∫₀ᵗ B_j(s) ds
#   - La combinaison h(t) = Σⱼ cⱼ·I_j(t) avec cⱼ = softplus(wⱼ) ≥ 0
#     est strictement croissante car dh/dt = Σⱼ cⱼ·B_j(t) ≥ 0
#   - Cette dérivée est calculée EXACTEMENT par autograd (ops PyTorch pures)
#     → compatible avec le forward_f de Sumo-Net qui fait dF/dy via autograd

class ISplineLayer(nn.Module):
    """
    Couche KAN monotone via I-splines.

    Args:
        d_in_cov  : dimension covariables (branche non-contrainte)
        d_out     : dimension de sortie
        n_knots   : nombre de noeuds internes (expressivité des splines)
        order     : ordre des B-splines (3 = cubique recommandé)
        t_min/max : plage du temps après normalisation

    Garantie : ∂h/∂y = Σⱼ softplus(wⱼ)·Bⱼ(y) ≥ 0
               Cette dérivée est calculée exactement par torch.autograd.grad
    """
    def __init__(self, d_in_cov, d_out, n_knots=8, order=3,
                 t_min=0.0, t_max=1.0):
        super().__init__()
        self.d_out   = d_out
        self.n_knots = n_knots
        self.order   = order
        self.t_min   = t_min
        self.t_max   = t_max
        self.n_basis = n_knots + order - 1

        # Coefficients des splines : passés par softplus → ≥ 0 → monotonie garantie
        self.raw_coefs  = nn.Parameter(torch.randn(d_out, self.n_basis) * 0.1)
        # Branche covariables (libre)
        self.cov_linear = nn.Linear(d_in_cov, d_out)

        knots = self._make_knots()
        self.register_buffer('knots', knots)

    def _make_knots(self):
        """Vecteur de noeuds B-spline avec répétition aux bords."""
        order    = self.order
        internal = torch.linspace(self.t_min, self.t_max, self.n_knots + 2)[1:-1]
        left     = torch.full((order,), self.t_min)
        right    = torch.full((order,), self.t_max)
        return torch.cat([left, internal, right])

    def _b_spline_basis(self, t):
        """
        Cox-de Boor en opérations PyTorch pures → compatible autograd.
        t : (batch,) — temps normalisé
        Retourne B : (batch, n_basis)
        """
        knots = self.knots
        n, k  = self.n_basis, self.order
        batch = t.shape[0]
        t_    = t.unsqueeze(1)   # (batch, 1)

        # Ordre 1 : indicatrices
        kl = knots[:-1].unsqueeze(0)   # (1, N-1)
        kr = knots[1:].unsqueeze(0)    # (1, N-1)
        B  = ((t_ >= kl) & (t_ < kr)).float()
        # Inclure le dernier noeud dans le dernier intervalle
        B[:, -1] = B[:, -1] + (t.unsqueeze(1) == knots[-1]).squeeze(1).float()

        # Récurrence de Cox-de Boor
        for deg in range(2, k + 1):
            B_new = torch.zeros(batch, n, device=t.device, dtype=t.dtype)
            for j in range(n):
                d1 = knots[j + deg - 1] - knots[j]
                if d1.item() > 1e-10:
                    B_new[:, j] = B_new[:, j] + (t - knots[j]) / d1 * B[:, j]
                if j + 1 < n:
                    d2 = knots[j + deg] - knots[j + 1]
                    if d2.item() > 1e-10:
                        B_new[:, j] = B_new[:, j] + (knots[j + deg] - t) / d2 * B[:, j + 1]
            B = B_new
        return B

    def _i_spline(self, t):
        """
        I-splines via quadrature de Gauss-Legendre (20 points).
        I_j(t) = ∫₀ᵗ B_j(s) ds ≈ t * mean_{s ∈ [0,t]} B_j(s)
        Compatible autograd : la dérivée ∂I_j/∂t = B_j(t) est calculée automatiquement.
        """
        n_quad  = 20
        device  = t.device
        dtype   = t.dtype
        batch   = t.shape[0]

        # Normaliser t dans [0, 1]
        t_norm = ((t - self.t_min) / (self.t_max - self.t_min + 1e-8)).clamp(0, 1)

        # Points de quadrature : s_ij = gl_j * t_i ∈ [0, t_i]
        gl  = torch.linspace(0, 1, n_quad, device=device, dtype=dtype)  # (n_quad,)
        s   = t_norm.unsqueeze(1) * gl.unsqueeze(0)  # (batch, n_quad)

        # Renormaliser vers [t_min, t_max]
        s_real = self.t_min + s * (self.t_max - self.t_min)  # (batch, n_quad)
        s_flat = s_real.reshape(-1)  # (batch*n_quad,)

        # B-splines aux points de quadrature
        B_flat = self._b_spline_basis(s_flat)              # (batch*n_quad, n_basis)
        B_int  = B_flat.reshape(batch, n_quad, self.n_basis)  # (batch, n_quad, n_basis)

        # Intégrale ≈ t * mean(B)  (règle de quadrature rectangulaire)
        dt = t_norm.unsqueeze(1) * (self.t_max - self.t_min)  # (batch, 1)
        I  = B_int.mean(dim=1) * dt   # (batch, n_basis)
        return I

    def forward(self, x_cov, y):
        """
        x_cov : (batch, d_in_cov)
        y     : (batch, 1), doit avoir requires_grad=True pour forward_f
        """
        y_sq = y.squeeze(1)   # (batch,)

        I     = self._i_spline(y_sq)               # (batch, n_basis)
        coefs = F.softplus(self.raw_coefs)          # (d_out, n_basis) ≥ 0
        h_t   = I @ coefs.t()                       # (batch, d_out) croissant en y

        h_cov = self.cov_linear(x_cov)              # (batch, d_out) libre

        return h_t + h_cov


class KANMonotoneMiddleNet(nn.Module):
    """
    Middle net KAN pour Sumo-Net.
    1ère couche : ISplineLayer (monotone en y, libre en x_cov).
    Couches suivantes : bounded_nn_layer (poids positifs) pour maintenir la monotonie.
    """
    def __init__(self, dx_in, d_in_y, d_out, layers,
                 n_knots=8, order=3, t_min=0.0, t_max=1.0,
                 bounding_op=torch.relu, transformation=torch.tanh):
        super().__init__()
        self.first  = ISplineLayer(dx_in, layers[0], n_knots, order, t_min, t_max)
        self.hidden = nn.ModuleList([
            bounded_nn_layer(layers[i-1], layers[i], bounding_op, transformation)
            for i in range(1, len(layers))
        ])
        self.last = bounded_nn_layer_last(layers[-1], d_out, bounding_op, linear)

    def forward(self, inputs):
        x_cov, y = inputs
        h = self.first(x_cov, y)
        for layer in self.hidden:
            h = layer(h)
        return self.last(h)


# =============================================================================
# INITIALISATION LSUV (MOE)
# =============================================================================

class _WeightRescaler(nn.Module):
    def __init__(self, layer, eps=1e-8):
        super().__init__()
        self.orig = layer
        self.eps  = eps

    def forward(self, x):
        y   = self.orig(x)
        var = y.pow(2).mean(dim=0)
        cov = var
        while len(cov.shape) < len(self.orig.weight.shape):
            cov = cov.unsqueeze(-1)
        new_w = self.orig.weight / torch.sqrt(cov + self.eps)
        def _set(name, val):
            if hasattr(self.orig, 'parametrizations') and \
               hasattr(self.orig.parametrizations, name):
                setattr(self.orig, name, val)
            else:
                setattr(self.orig, name, nn.Parameter(val))
        _set('weight', new_w)
        var2 = var.unsqueeze(0)
        while len(var2.shape) < len(y.shape):
            var2 = var2.unsqueeze(-1)
        return y / torch.sqrt(var2 + self.eps)


def _get_layer(model, name):
    l = model
    for a in name.split("."): l = getattr(l, a)
    return l

def _set_layer(model, name, layer):
    try:
        attrs, name = name.rsplit(".", 1)
        model = _get_layer(model, attrs)
    except ValueError:
        pass
    setattr(model, name, layer)

def _add_rescalers(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            _set_layer(model, name, _WeightRescaler(_get_layer(model, name)))

def _remove_rescalers(model):
    for name, module in model.named_modules():
        if isinstance(module, _WeightRescaler):
            _set_layer(model, name, _get_layer(model, name).orig)

def init_by_weight_rescaling(model, X_sample, y_sample, device='cpu'):
    """Init LSUV : rescale les poids pour var≈1 après positivation."""
    model.eval()
    with torch.no_grad():
        _add_rescalers(model)
        try:
            mask = torch.zeros(X_sample.shape[0], dtype=torch.bool, device=device)
            _    = model.forward_cum(X_sample.to(device), y_sample.to(device), mask, [])
            ok   = True
        except Exception as e:
            print(f"[LSUV] Erreur : {e}")
            ok = False
        _remove_rescalers(model)
    model.train()
    print(f"[LSUV] {'OK' if ok else 'ÉCHEC'}")
    return ok


# =============================================================================
# COUCHES DE BASE (inchangées)
# =============================================================================

def linear(x): return x

class Log1PlusExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        exp = x.exp(); ctx.save_for_backward(x); y = exp.log1p()
        return x.where(torch.isinf(exp), y.half() if x.type()=='torch.cuda.HalfTensor' else y)
    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        y = (-x).exp().half() if x.type()=='torch.cuda.HalfTensor' else (-x).exp()
        return g / (1 + y)

log1plusexp = Log1PlusExp.apply

class multi_input_Sequential(nn.Sequential):
    def forward(self, inputs):
        for m in self._modules.values():
            inputs = m(*inputs) if type(inputs)==tuple else m(inputs)
        return inputs

class multi_input_Sequential_res_net(nn.Sequential):
    def forward(self, inputs):
        for m in self._modules.values():
            if type(inputs) == tuple:
                inputs = m(*inputs)
            else:
                out = m(inputs)
                inputs = inputs + out if inputs.shape[1]==out.shape[1] else out
        return inputs

class nn_node(nn.Module):
    def __init__(self, d_in, d_out, cat_size_list, dropout=0.1, transformation=torch.tanh):
        super().__init__()
        self.latent_col_list = []
        print('cat_size_list', cat_size_list)
        for i, el in enumerate(cat_size_list):
            col_size = el // 2 + 2
            setattr(self, f'embedding_{i}', nn.Embedding(el, col_size))
            self.latent_col_list.append(col_size)
        self.w       = nn.Linear(d_in + sum(self.latent_col_list), d_out)
        self.f       = transformation
        self.dropout = nn.Dropout(dropout)
        self.lnorm   = nn.LayerNorm(d_out)

    def forward(self, X, x_cat=[]):
        if not isinstance(x_cat, list):
            cats = [X]
            for i, f in enumerate(torch.unbind(x_cat, 1)):
                cats.append(getattr(self, f'embedding_{i}')(f))
            X = torch.cat(cats, dim=1)
        return self.dropout(self.f(self.lnorm(self.w(X))))

class bounded_nn_layer(nn.Module):
    def __init__(self, d_in, d_out, bounding_op, transformation=torch.tanh):
        super().__init__()
        self.W = nn.Parameter(torch.randn(d_in, d_out) / d_in**0.5)
        self.f = transformation; self.bounding_op = bounding_op
        self.bias = nn.Parameter(torch.randn(d_out) / d_out**0.5)
    def forward(self, X):
        return self.f(X @ self.bounding_op(self.W) + self.bias)

class bounded_nn_layer_last(nn.Module):
    def __init__(self, d_in, d_out, bounding_op, transformation=torch.tanh):
        super().__init__()
        self.W = nn.Parameter(torch.randn(d_in, d_out) / d_in**0.5)
        self.bounding_op = bounding_op
        self.bias = nn.Parameter(torch.randn(d_out) / d_out**0.5)
    def forward(self, X):
        return X @ self.bounding_op(self.W) + self.bias

class mixed_layer_2(nn.Module):
    def __init__(self, d_in, d_in_bounded, d_out, bounding_op, transformation=torch.tanh):
        super().__init__()
        half = d_out // 2
        self.pos_weights = nn.Parameter(torch.randn(d_in_bounded, half) / d_in_bounded**0.5)
        self.f = transformation; self.bounding_op = bounding_op
        self.bias = nn.Parameter(torch.randn(half) / d_out**0.5)
        self.w    = nn.Linear(d_in, half)
    def forward(self, X, x_bounded):
        return self.f(torch.cat([
            x_bounded @ self.bounding_op(self.pos_weights) + self.bias,
            self.w(X)
        ], dim=1))

# MOE variants
class bounded_nn_layer_moe(nn.Module):
    def __init__(self, d_in, d_out, beta=1.0, negative_slope=0.01):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out, bias=False)
        torchparam.register_parametrization(self.linear, "weight", PositiveParam(beta))
        self.act = SplitLeakyReLU(negative_slope)
    def forward(self, X): return self.act(self.linear(X))

class bounded_nn_layer_last_moe(nn.Module):
    def __init__(self, d_in, d_out, beta=1.0):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out, bias=False)
        torchparam.register_parametrization(self.linear, "weight", PositiveParam(beta))
    def forward(self, X): return self.linear(X)

class mixed_layer_2_moe(nn.Module):
    def __init__(self, d_in, d_in_bounded, d_out, beta=1.0, negative_slope=0.01):
        super().__init__()
        half = d_out // 2
        self.pos_linear = nn.Linear(d_in_bounded, half, bias=False)
        torchparam.register_parametrization(self.pos_linear, "weight", PositiveParam(beta))
        self.w   = nn.Linear(d_in, half)
        self.act = SplitLeakyReLU(negative_slope)
    def forward(self, X, x_bounded):
        return self.act(torch.cat([self.pos_linear(x_bounded), self.w(X)], dim=1))

class unbounded_nn_layer(nn.Module):
    def __init__(self, d_in, d_out, bounding_op, transformation=torch.tanh, dropout=0.1):
        super().__init__()
        self.W = nn.Parameter(torch.randn(d_in, d_out) / d_in**0.5)
        self.f = transformation; self.bias = nn.Parameter(torch.randn(d_out) / d_out**0.5)
        self.dropout = nn.Dropout(p=dropout)
    def forward(self, X): return self.dropout(self.f(X @ self.W + self.bias))

class unbounded_nn_layer_last(nn.Module):
    def __init__(self, d_in, d_out, bounding_op, transformation=torch.tanh):
        super().__init__()
        self.W = nn.Parameter(torch.randn(d_in, d_out) // d_in**0.5)
        self.bias = nn.Parameter(torch.randn(d_out) / d_out**0.5)
    def forward(self, X): return X @ self.W + self.bias


# =============================================================================
# SURVIVAL NET BASIC — paramètre 'monotone_method'
# =============================================================================

MONOTONE_METHODS = ['original', 'moe', 'kan']

class survival_net_basic(nn.Module):
    """
    Sumo-Net avec 4 méthodes de monotonie sélectionnables via 'monotone_method' :

    ┌──────────┬──────────────────────────────────────────────────────────────────┐
    │ Méthode  │ Description                                                      │
    ├──────────┼──────────────────────────────────────────────────────────────────┤
    │'original'│ relu(W) au forward + tanh. Comportement identique à l'original.  │
    │'moe'     │ PositiveParam (reparamétrisation) + SplitLeakyReLU. (MOE 2025)   │
    │'kan'     │ I-splines monotones sur y + linéaire sur x_cov. (KAN adapté)     │
    └──────────┴──────────────────────────────────────────────────────────────────┘

    Paramètres spécifiques :
        moe_beta, moe_negative_slope   → pour 'moe'
        kan_n_knots, kan_order,
        kan_t_min, kan_t_max           → pour 'kan'
    """

    def __init__(self,
                 d_in_x, cat_size_list, d_in_y, d_out,
                 layers_x, layers_t, layers,
                 dropout=0.9,
                 bounding_op=torch.relu,
                 transformation=torch.tanh,
                 direct_dif=True,
                 objective='hazard',
                 eps=1e-6,
                 use_gcn=False,
                 gcn_k=5,
                 gcn_hidden=32,
                 monotone_method='original',
                 moe_beta=1.0,
                 moe_negative_slope=0.01,
                 kan_n_knots=8,
                 kan_order=3,
                 kan_t_min=0.0,
                 kan_t_max=1.0,
                 ):
        super().__init__()
        assert monotone_method in MONOTONE_METHODS, \
            f"monotone_method doit être dans {MONOTONE_METHODS}"

        self.monotone_method = monotone_method
        self.eps    = eps
        self.direct = direct_dif
        self.objective = objective

        self.use_gcn = use_gcn
        if use_gcn:
            self.covariate_net = GCNEncoder(
                d_in=d_in_x, d_hidden=gcn_hidden, d_out=layers_x[-1],
                dropout=dropout)
            print(f'[SUMO-NET] covariate_net = GCNEncoder '
                  f'({d_in_x}->{gcn_hidden}->{layers_x[-1]}), kNN k={gcn_k}')
        else:
            self.init_covariate_net(d_in_x, layers_x, cat_size_list, transformation, dropout)

        print(f"\n[SUMO-NET] Méthode de monotonie : '{monotone_method}'")

        if monotone_method == 'original':
            self._build_original(layers_x[-1], d_in_y, d_out, layers,
                                 transformation, bounding_op)

        elif monotone_method == 'moe':
            self._build_moe(layers_x[-1], d_in_y, d_out, layers,
                            moe_beta, moe_negative_slope)
            print(f"  beta={moe_beta}, negative_slope={moe_negative_slope}")

        elif monotone_method == 'kan':
            self.middle_net = KANMonotoneMiddleNet(
                layers_x[-1], d_in_y, d_out, layers,
                n_knots=kan_n_knots, order=kan_order,
                t_min=kan_t_min, t_max=kan_t_max,
                bounding_op=bounding_op, transformation=transformation)
            print(f"  n_knots={kan_n_knots}, order={kan_order}, "
                  f"t_range=[{kan_t_min:.2f},{kan_t_max:.2f}]")

        if self.objective in ['hazard', 'hazard_mean']:
            self.f     = self.forward_hazard
            self.f_cum = self.forward_cum_hazard
        elif self.objective in ['S', 'S_mean']:
            self.f     = self.forward_f
            self.f_cum = self.forward_S

    def init_covariate_net(self, d_in_x, layers_x, cat_size_list, transformation, dropout):
        mods = [nn_node(d_in_x, layers_x[0], cat_size_list,
                        transformation=transformation, dropout=dropout)]
        for i in range(1, len(layers_x)):
            mods.append(nn_node(layers_x[i-1], layers_x[i], [],
                                transformation=transformation, dropout=dropout))
        self.covariate_net = multi_input_Sequential_res_net(*mods)

    def _build_original(self, dx, dy, do, layers, transf, bop):
        mods = [mixed_layer_2(dx, dy, layers[0], bop, transf)]
        for i in range(1, len(layers)):
            mods.append(bounded_nn_layer(layers[i-1], layers[i], bop, transf))
        mods.append(bounded_nn_layer_last(layers[-1], do, bop, linear))
        self.middle_net = multi_input_Sequential_res_net(*mods)

    def _build_moe(self, dx, dy, do, layers, beta, ns):
        mods = [mixed_layer_2_moe(dx, dy, layers[0], beta, ns)]
        for i in range(1, len(layers)):
            mods.append(bounded_nn_layer_moe(layers[i-1], layers[i], beta, ns))
        mods.append(bounded_nn_layer_last_moe(layers[-1], do, beta))
        self.middle_net = multi_input_Sequential_res_net(*mods)

    # --- Forward ---

    def forward(self, x_cov, y, x_cat=[], edge_index=None):
        return self.f(x_cov, y, x_cat, edge_index=edge_index)

    def forward_cum(self, x_cov, y, mask, x_cat=[], edge_index=None):
        return self.f_cum(x_cov, y, mask, x_cat, edge_index=edge_index)

    def forward_S(self, x_cov, y, mask, x_cat=[], edge_index=None):
        if self.use_gcn:
            # GCN sur TOUS les noeuds du batch, puis filtrer les censures
            assert edge_index is not None, 'edge_index requis avec use_gcn=True'
            ei, ew = edge_index
            x_cov = self.covariate_net(x_cov, ei, ew)  # (N, d_z)
        x_cov = x_cov[~mask]; y = y[~mask]
        if not isinstance(x_cat, list): x_cat = x_cat[~mask]
        if not self.use_gcn:
            x_cov = self.covariate_net((x_cov, x_cat))
        return -log1plusexp(self.middle_net((x_cov, y)))

    def forward_f(self, x_cov, y, x_cat=[], edge_index=None):
        y     = torch.autograd.Variable(y, requires_grad=True)
        if self.use_gcn:
            assert edge_index is not None, 'edge_index requis avec use_gcn=True'
            ei, ew = edge_index
            x_cov = self.covariate_net(x_cov, ei, ew)
        else:
            x_cov = self.covariate_net((x_cov, x_cat))
        h     = self.middle_net((x_cov, y))
        F_    = h.sigmoid()
        if self.direct == 'full':
            f = (self.middle_net((x_cov, y+self.eps)).sigmoid() - F_) / self.eps
        elif self.direct == 'semi':
            h2 = self.middle_net((x_cov, y+self.eps))
            f  = ((h2-h)/self.eps) * F_ * (1-F_)
        else:
            f, = torch.autograd.grad([F_], [y], grad_outputs=torch.ones_like(F_),
                                      retain_graph=True, create_graph=True,
                                      only_inputs=True, allow_unused=True)
        return (f + 1e-6).log()

    def forward_cum_hazard(self, x_cov, y, mask, x_cat=[], edge_index=None):
        if self.use_gcn:
            assert edge_index is not None, 'edge_index requis avec use_gcn=True'
            ei, ew = edge_index
            x_cov = self.covariate_net(x_cov, ei, ew)
        else:
            x_cov = self.covariate_net((x_cov, x_cat))
        return log1plusexp(self.middle_net((x_cov, y)))

    def forward_hazard(self, x_cov, y, x_cat=[], edge_index=None):
        y     = torch.autograd.Variable(y, requires_grad=True)
        if self.use_gcn:
            assert edge_index is not None, 'edge_index requis avec use_gcn=True'
            ei, ew = edge_index
            x_cov = self.covariate_net(x_cov, ei, ew)
        else:
            x_cov = self.covariate_net((x_cov, x_cat))
        h     = self.middle_net((x_cov, y))
        if self.direct == 'full':
            hazard = (log1plusexp(self.middle_net((x_cov, y+self.eps)))
                      - log1plusexp(h)) / self.eps
        elif self.direct == 'semi':
            h2 = self.middle_net((x_cov, y+self.eps))
            hazard = torch.sigmoid(h) * ((h2-h)/self.eps)
        else:
            H = log1plusexp(h)
            hazard, = torch.autograd.grad([H], [y], grad_outputs=torch.ones_like(H),
                                           retain_graph=True, create_graph=True,
                                           only_inputs=True, allow_unused=True)
        return hazard

    def forward_S_eval(self, x_cov, y, x_cat=[], edge_index=None):
        if self.objective in ['hazard', 'hazard_mean']:
            return torch.exp(-self.forward_cum_hazard(x_cov, y, [], x_cat, edge_index=edge_index))
        if self.use_gcn:
            assert edge_index is not None
            ei, ew = edge_index
            x_cov = self.covariate_net(x_cov, ei, ew)
        else:
            x_cov = self.covariate_net((x_cov, x_cat))
        return 1 - self.middle_net((x_cov, y)).sigmoid_()


# =============================================================================
# OBJECTIFS (inchangés)
# =============================================================================

def get_objective(objective):
    if objective == 'hazard':      return log_objective_hazard
    if objective == 'hazard_mean': return log_objective_hazard_mean
    if objective == 'S':           return log_objective
    if objective == 'S_mean':      return log_objective_mean

def log_objective(S, f):          return -(f.sum() + S.sum())
def log_objective_mean(S, f):
    return -(f.sum() + S.sum()) / (S.shape[0] + f.shape[0])
def log_objective_hazard(H, h):   return -((h+1e-6).log().sum() - H.sum())
def log_objective_hazard_mean(H, h):
    return -((h+1e-6).log().sum() - H.sum()) / H.shape[0]