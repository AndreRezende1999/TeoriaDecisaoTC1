# AM-GVNS-TSP — implementação didática em Python
# Leia as instruções de uso na mensagem que acompanha este arquivo.

import time
import math
import random
from copy import deepcopy
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

# -------- I/O: leitura flexível de CSVs (matriz ou edge list) ----------
def read_cost_matrix(path: str) -> Tuple[np.ndarray, List[str]]:
    """
    Lê CSV em dois formatos:
      - matriz quadrada (com ou sem rótulos)
      - edge-list com colunas tipo from,to,cost
    Retorna (matriz numpy, lista_de_nomes)
    """
    try:
        df = pd.read_csv(path, header=0)
    except Exception as e:
        raise FileNotFoundError(f"Não foi possível abrir '{path}': {e}")

    cols_lower = [c.lower() for c in df.columns]
    if any(c in cols_lower for c in ("from", "source", "orig", "origin")) and \
       any(c in cols_lower for c in ("to", "dest", "destination")) and \
       any(c in cols_lower for c in ("cost", "distance", "time", "value")):
        col_map = {c.lower(): c for c in df.columns}
        col_from = next(col_map[k] for k in ("from", "source", "orig", "origin") if k in col_map)
        col_to = next(col_map[k] for k in ("to", "dest", "destination") if k in col_map)
        col_cost = next(col_map[k] for k in ("cost", "distance", "time", "value") if k in col_map)
        cities = sorted(set(df[col_from].unique()).union(set(df[col_to].unique())), key=lambda x: str(x))
        idx = {c:i for i,c in enumerate(cities)}
        n = len(cities)
        mat = np.full((n, n), np.inf, dtype=float)
        for _, row in df.iterrows():
            i = idx[row[col_from]]
            j = idx[row[col_to]]
            mat[i,j] = float(row[col_cost])
        return mat, cities

    first_col = df.columns[0]
    if df.shape[0] == df.shape[1] - 1:
        city_names = list(df[first_col].astype(str).values)
        mat = df.drop(columns=[first_col]).values.astype(float)
        return mat, city_names
    if df.shape[0] == df.shape[1]:
        try:
            mat = df.values.astype(float)
            city_names = [str(i) for i in range(mat.shape[0])]
            return mat, city_names
        except Exception:
            city_names = list(df.columns.astype(str))
            mat = df.values.astype(float)
            return mat, city_names

    vals = df.values.flatten().astype(float)
    n = int(math.sqrt(len(vals)))
    mat = np.full((n,n), np.inf)
    mat.flat[:len(vals)] = vals[:n*n]
    city_names = [str(i) for i in range(n)]
    return mat, city_names

def load_or_create_example():
    """
    Gera matriz de exemplo (tempos e distâncias) quando arquivos não existirem.
    """
    n = 12
    random.seed(42)
    coords = np.random.rand(n, 2) * 100
    dist = np.zeros((n,n))
    time_mat = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if i == j:
                dist[i,j] = 0.0
                time_mat[i,j] = 0.0
            else:
                d = math.hypot(coords[i,0]-coords[j,0], coords[i,1]-coords[j,1])
                dist[i,j] = d
                speed = random.uniform(30, 70)
                time_mat[i,j] = d / speed + random.uniform(0.0, 0.1)
    cities = [f"C{i}" for i in range(n)]
    print("Exemplo gerado com 12 cidades (coordenadas aleatórias).")
    return time_mat, dist, cities

# ------------------- utilitários TSP ---------------------------------
def tour_cost(tour: List[int], C: np.ndarray) -> float:
    """Custo total do tour (fecha o ciclo)."""
    n = len(tour)
    total = 0.0
    for i in range(n):
        a = tour[i]
        b = tour[(i+1) % n]
        total += C[a,b]
    return total

def make_pos(tour: List[int]) -> Dict[int,int]:
    return {v:i for i,v in enumerate(tour)}

# ------------------- movimentos e deltas ------------------------------
def delta_2opt(tour: List[int], i: int, k: int, C: np.ndarray) -> float:
    n = len(tour)
    a, b = tour[i], tour[(i+1) % n]
    c, d = tour[k], tour[(k+1) % n]
    before = C[a,b] + C[c,d]
    after = C[a,c] + C[b,d]
    return before - after

def apply_2opt(tour: List[int], i: int, k: int) -> List[int]:
    new = tour[:i+1] + tour[i+1:k+1][::-1] + tour[k+1:]
    return new

def enumerate_2opt_first_improve(tour: List[int], C: np.ndarray, candidate_list: Optional[Dict[int, List[int]]] = None):
    n = len(tour)
    if candidate_list is None:
        for i in range(n-1):
            for k in range(i+2, n if i>0 else n-1):
                gain = delta_2opt(tour, i, k, C)
                if gain > 1e-12:
                    return True, apply_2opt(tour, i, k)
        return False, tour
    else:
        pos = make_pos(tour)
        for i in range(n-1):
            a = tour[i]
            for cand in candidate_list.get(a, []):
                k = pos[cand]
                if k <= i:
                    continue
                gain = delta_2opt(tour, i, k, C)
                if gain > 1e-12:
                    return True, apply_2opt(tour, i, k)
        return False, tour

def enumerate_oropt_first_improve(tour: List[int], C: np.ndarray, block_size: int = 1):
    n = len(tour)
    if block_size < 1 or block_size >= n:
        return False, tour
    for i in range(n):
        j = i + block_size - 1
        block = tour[i:j+1]
        rest = tour[:i] + tour[j+1:]
        for pos_ins in range(len(rest)+1):
            new = rest[:pos_ins] + block + rest[pos_ins:]
            if new == tour:
                continue
            old_cost = tour_cost(tour, C)
            new_cost = tour_cost(new, C)
            if new_cost + 1e-12 < old_cost:
                return True, new
    return False, tour

def random_double_bridge(tour: List[int]) -> List[int]:
    n = len(tour)
    if n < 8:
        t = tour[:]
        random.shuffle(t)
        return t
    pts = sorted(random.sample(range(1, n), 4))
    a, b, c, d = pts
    A = tour[0:a]
    B = tour[a:b]
    Cseg = tour[b:c]
    D = tour[c:d]
    E = tour[d:]
    new = A + Cseg + B + E + D
    return new

# ------------------- heurística construtiva GRNI ----------------------
def constructive_grni(C: np.ndarray, rcl_size: int = 5) -> List[int]:
    n = C.shape[0]
    start = random.randrange(n)
    tour = [start]
    unvisited = set(range(n)) - {start}
    while unvisited:
        costs = []
        for u in unvisited:
            best_inc = float('inf')
            for pos in range(len(tour)):
                a = tour[pos]
                b = tour[(pos+1) % len(tour)]
                inc = C[a,u] + C[u,b] - C[a,b]
                if inc < best_inc:
                    best_inc = inc
            costs.append((u, best_inc))
        costs.sort(key=lambda x: x[1])
        r = max(1, min(rcl_size, len(costs)))
        rcl = costs[:r]
        choice = random.choice(rcl)[0]
        best_pos = None
        best_inc = float('inf')
        for pos in range(len(tour)):
            a = tour[pos]
            b = tour[(pos+1) % len(tour)]
            inc = C[a,choice] + C[choice,b] - C[a,b]
            if inc < best_inc:
                best_inc = inc
                best_pos = pos+1
        tour = tour[:best_pos] + [choice] + tour[best_pos:]
        unvisited.remove(choice)
    return tour

# ------------------- VND ----------------------------------------------
def VND(S: List[int], C: np.ndarray, lmax: int = 3, use_candidate_list: bool = True) -> List[int]:
    n = len(S)
    candidate_list = None
    if use_candidate_list:
        k = min(10, n-1)
        candidate_list = {}
        for i in range(n):
            neighs = np.argsort(C[i,:])[:k+1]
            candidate_list[i] = [int(x) for x in neighs if int(x) != i][:k]
    l = 1
    current = S[:]
    while l <= lmax:
        if l == 1:
            found, new = enumerate_2opt_first_improve(current, C, candidate_list)
        elif l == 2:
            found, new = enumerate_oropt_first_improve(current, C, block_size=1)
            if not found:
                found, new = enumerate_oropt_first_improve(current, C, block_size=2)
        elif l == 3:
            candidate = random_double_bridge(current)
            candidate = small_vnd(candidate, C)
            old_cost = tour_cost(current, C)
            new_cost = tour_cost(candidate, C)
            if new_cost + 1e-12 < old_cost:
                found = True
                new = candidate
            else:
                found = False
                new = current
        else:
            found = False
            new = current

        if found:
            current = new[:]
            l = 1
        else:
            l += 1
    return current

def small_vnd(S: List[int], C: np.ndarray) -> List[int]:
    cur = S[:]
    improved = True
    while improved:
        improved = False
        f, new = enumerate_2opt_first_improve(cur, C, None)
        if f:
            cur = new[:]
            improved = True
            continue
        f, new = enumerate_oropt_first_improve(cur, C, 1)
        if f:
            cur = new[:]
            improved = True
    return cur

# ------------------- Shaking ------------------------------------------
def shake(S: List[int], k: int) -> List[int]:
    n = len(S)
    if k == 1:
        i = random.randrange(0, n-1)
        kpos = random.randrange(i+1, n)
        return apply_2opt(S, i, kpos)
    elif k == 2:
        b = random.choice([1,2])
        i = random.randrange(0, n)
        j = (i + b - 1) % n
        if i <= j:
            block = S[i:j+1]
            rest = S[:i] + S[j+1:]
        else:
            block = S[i:] + S[:j+1]
            rest = S[j+1:i]
        pos_ins = random.randrange(0, len(rest)+1)
        new = rest[:pos_ins] + block + rest[pos_ins:]
        return new
    else:
        return random_double_bridge(S)

# ------------------- Redução de instância (NOVO) ----------------------
def reduce_instance(C: np.ndarray, cities: List[str], m: int, seed: int = 42) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Seleciona aleatoriamente m cidades e devolve:
      - C_sub (matriz m x m)
      - cities_sub (nomes)
      - idx_map (índices originais -> para referência)
    """
    n = C.shape[0]
    m = min(m, n)
    rnd = random.Random(seed)
    subset = sorted(rnd.sample(range(n), m))
    C_sub = C[np.ix_(subset, subset)]
    cities_sub = [cities[i] for i in subset]
    return C_sub, cities_sub, subset

# ------------------- AM-GVNS principal -------------------------------
def AM_GVNS_TSP(C: np.ndarray, params: Dict) -> Tuple[List[int], float]:
    t0 = time.time()
    n = C.shape[0]
    kmax = params.get("kmax", 3)
    max_time = params.get("max_time", 30)
    M = params.get("M_starts", 5)
    rcl = params.get("rcl_size", 5)
    adapt = params.get("use_adapt", True)
    success_counts = [0] * (kmax+1)
    best_overall = None
    best_cost = float('inf')
    for s in range(M):
        S0 = constructive_grni(C, rcl_size=rcl)
        S0 = VND(S0, C)
        c0 = tour_cost(S0, C)
        if c0 < best_cost:
            best_cost = c0
            best_overall = S0[:]
    iter_count = 0
    neighborhoods = list(range(1, kmax+1))
    while time.time() - t0 < max_time:
        iter_count += 1
        S = best_overall[:]
        if adapt and iter_count % 10 == 0:
            ranked = sorted(neighborhoods, key=lambda k: -success_counts[k])
            neighborhoods = ranked
        for k in neighborhoods:
            Sprime = shake(S, k)
            Sprime = VND(Sprime, C)
            cost_sprime = tour_cost(Sprime, C)
            if cost_sprime + 1e-12 < best_cost:
                best_cost = cost_sprime
                best_overall = Sprime[:]
                success_counts[k] += 1
                break
        if tour_cost(S, C) - 1e-12 >= best_cost:
            if random.random() < 0.2:
                candidate = random_double_bridge(best_overall)
                candidate = small_vnd(candidate, C)
                cc = tour_cost(candidate, C)
                if cc + 1e-12 < best_cost:
                    best_cost = cc
                    best_overall = candidate[:]
    total_time = time.time() - t0
    return best_overall, best_cost

# ------------------- execução padrão ---------------------------------
def main():
    print("AM-GVNS-TSP (Python) — procurando 'tempo.csv' e 'distancia.csv'.")
    try:
        time_mat, cities_time = read_cost_matrix("tempo.csv")
        print("Arquivo 'tempo.csv' carregado com sucesso.")
    except Exception:
        print("Arquivo 'tempo.csv' não encontrado - gerando exemplo.")
        time_mat, _, cities_time = load_or_create_example()
    try:
        dist_mat, cities_dist = read_cost_matrix("distancia.csv")
        print("Arquivo 'distancia.csv' carregado com sucesso.")
    except Exception:
        print("Arquivo 'distancia.csv' não encontrado - gerando exemplo.")
        _, dist_mat, cities_dist = load_or_create_example()

    if len(cities_time) == len(cities_dist) and all(ct == cd for ct, cd in zip(cities_time, cities_dist)):
        cities = cities_time
    else:
        n = max(time_mat.shape[0], dist_mat.shape[0])
        cities = [f"C{i}" for i in range(n)]
        def fit(mat, n):
            M = np.full((n,n), np.inf)
            m = mat.shape[0]
            M[:m,:m] = mat
            return M
        time_mat = fit(time_mat, n)
        dist_mat = fit(dist_mat, n)

    # default_choice = 1 (tempo) ou 2 (distância)
    default_choice = 1
    if default_choice == 1:
        C_full = time_mat; objective = "Tempo"
    else:
        C_full = dist_mat; objective = "Distância"

    # ------------------- parâmetros de redução (NOVO) -------------------
    USE_REDUCTION = True     # ligue/desligue a redução aqui
    SUBSET_SIZE   = 50       # tamanho do subconjunto (ex.: 30~80)
    RANDOM_SEED   = 42       # seed para reprodutibilidade
    AUTO_REDUCE_IF_BIGGER = True  # reduz automaticamente se n > SUBSET_SIZE

    n_full = C_full.shape[0]
    if USE_REDUCTION and (AUTO_REDUCE_IF_BIGGER and n_full > SUBSET_SIZE or not AUTO_REDUCE_IF_BIGGER):
        C, cities_used, idx_map = reduce_instance(C_full, cities, SUBSET_SIZE, RANDOM_SEED)
        print(f"[Redução] Usando subconjunto de {len(cities_used)} cidades de {n_full} totais.")
    else:
        C = C_full
        cities_used = cities
        idx_map = list(range(n_full))

    # parâmetros do VNS/GVNS
    params = {"max_time": 30, "kmax": 3, "M_starts": 8, "rcl_size": 5, "use_adapt": True}

    # ajuste simples: se não reduzir e N for muito grande, considere vizinhança menor
    if not USE_REDUCTION and n_full >= 180:
        params["kmax"] = 2  # usar só 2-opt + Or-opt
        params["M_starts"] = 5
        params["rcl_size"] = 3
        print("[Ajuste] Instância grande sem redução: kmax=2, M_starts=5, rcl_size=3.")

    print(f"Executando AM-GVNS-TSP para otimizar: {objective} (tempo limite {params['max_time']}s)")
    tstart = time.time()
    best_tour, best_cost = AM_GVNS_TSP(C, params)
    elapsed = time.time() - tstart

    # nomes das cidades do subconjunto (se houver)
    tour_named = [cities_used[i] for i in best_tour]
    print("\nMelhor rota encontrada:")
    print(" -> ".join(tour_named) + " -> " + tour_named[0])
    print(f"Custo total ({objective}): {best_cost:.6f}")
    print(f"Tempo de execução: {elapsed:.2f} s")

    # (Opcional) se quiser mapear de volta aos índices da instância completa:
    # best_indices_in_full = [idx_map[i] for i in best_tour]
    # print("Índices (na instância completa):", best_indices_in_full)

if __name__ == "__main__":
    main()