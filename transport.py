import numpy as np
from collections import deque, defaultdict
import math

EPS = 1e-8  # tiny epsilon used for degeneracy

class TransportProblem:
    """
    TransportProblem:
      - cost: (m x n) cost matrix (minimization)
      - supply: length-m array
      - demand: length-n array
      - allocations: m x n matrix of allocated quantities (0 = empty)
      - keeps original copies in self.orig_*
    """

    def __init__(self, costMatrix, type='min', supply=None, demand=None):
        costMatrix = np.array(costMatrix, dtype=float)
        m, n = costMatrix.shape

        if supply is None or demand is None:
            raise ValueError("supply and demand must be provided")

        supply = np.array(supply, dtype=float)
        demand = np.array(demand, dtype=float)

        if abs(supply.sum() - demand.sum()) > 1e-6:
            raise ValueError("Total supply must equal total demand for balanced transportation.")

        # If maximize, convert to minimization by subtracting from max cost
        if type.lower().startswith('max'):
            Cmax = np.max(costMatrix)
            costMatrix = Cmax - costMatrix

        self.m = m
        self.n = n
        self.cost = costMatrix.copy()
        self.supply = supply.copy()
        self.demand = demand.copy()

        # originals for notes / reference
        self.orig_cost = costMatrix.copy()
        self.orig_supply = supply.copy()
        self.orig_demand = demand.copy()

        # allocations matrix: zeros initially
        self.alloc = np.zeros((m, n), dtype=float)

        # helper to mark which cells are basic (allocated) vs non-basic
        # A cell is considered basic if alloc>0 (but degeneracy may add EPS)
        self.basic = np.zeros((m, n), dtype=bool)

    def print_state(self, title="Current allocations"):
        """Print current allocations matrix, remaining supply and demand, and current cost."""
        print("\n" + "="*60)
        print(title)
        print("="*60)
        print("Cost matrix (minimization form):")
        print(self.cost)
        print("\nAllocations (quantity at (i,j)):")
        print(self.alloc)
        print("\nBasic cells (True = allocated / in basis):")
        print(self.basic.astype(int))
        print("\nRemaining supply (rows):", self.supply)
        print("Remaining demand (cols):", self.demand)
        total_cost = np.sum(self.alloc * self.cost)
        print(f"\nTotal transportation cost (current): {total_cost:.6f}")
        print("="*60 + "\n")

    # Utility methods used by MODI
    def ensure_non_degenerate(self):
        """
        Ensure number of basic variables = m + n - 1 (non-degenerate).
        If degenerate, add tiny epsilon allocations to some empty cells to reach basis size.
        """
        required = self.m + self.n - 1
        current = np.count_nonzero(self.basic)
        if current >= required:
            return

        # Find empty cells (not basic)
        empties = [(i, j) for i in range(self.m) for j in range(self.n) if not self.basic[i, j]]
        # we'll add epsilon to some empty cells but must avoid creating loops that break feasibility
        # simple strategy: iterate empties and add EPS until count satisfied
        idx = 0
        while current < required and idx < len(empties):
            i, j = empties[idx]
            # add epsilon as pseudo-allocation (mark basic)
            self.alloc[i, j] += EPS
            self.basic[i, j] = True
            current += 1
            idx += 1
        if current < required:
            raise RuntimeError("Could not fix degeneracy (not enough empty cells).")

    def occupied_cells(self):
        return [(i, j) for i in range(self.m) for j in range(self.n) if self.basic[i, j]]

    def compute_uv(self):
        """
        Compute potentials u (rows) and v (cols) using current basic cells.
        Returns arrays u (m,) and v (n,) with None for unknowns if graph disconnected.
        """
        u = [None]*self.m
        v = [None]*self.n

        # We'll set u[0] = 0 arbitrarily (if at least one basic cell exists)
        basics = self.occupied_cells()
        if not basics:
            return u, v

        u[basics[0][0]] = 0.0
        changed = True
        while changed:
            changed = False
            for (i, j) in basics:
                cij = self.cost[i, j]
                if u[i] is not None and v[j] is None:
                    v[j] = cij - u[i]
                    changed = True
                elif v[j] is not None and u[i] is None:
                    u[i] = cij - v[j]
                    changed = True
        return u, v

    def compute_delta(self, u, v):
        """
        For each non-basic (i,j), delta = cost[i,j] - (u_i + v_j).
        Return matrix delta with None for basic cells.
        """
        delta = np.full((self.m, self.n), None, dtype=object)
        for i in range(self.m):
            for j in range(self.n):
                if not self.basic[i, j]:
                    # if u or v undefined, delta remains None
                    if u[i] is None or v[j] is None:
                        delta[i, j] = None
                    else:
                        delta[i, j] = self.cost[i, j] - (u[i] + v[j])
                else:
                    delta[i, j] = None
        return delta

    def find_most_negative_delta(self, delta):
        """Return (i,j, delta_val) for the most negative delta. If none negative, return None."""
        min_val = 0
        cell = None
        for i in range(self.m):
            for j in range(self.n):
                d = delta[i, j]
                if d is None:
                    continue
                if d < min_val:
                    min_val = d
                    cell = (i, j)
        if cell is None:
            return None
        return (cell[0], cell[1], min_val)

    def find_cycle(self, start):
        """
        Given a start cell (entering non-basic), find a closed loop that alternates horizontal and vertical moves
        using currently basic cells plus the start cell. Return ordered list of coordinates forming the loop.
        Approach: treat cells as grid nodes; need a cycle that alternates directions and uses only cells where basic==True
        except start which may be non-basic. We'll do a DFS that alternates orientation.
        """

        # nodes available for traversal: basic cells plus the start
        allowed = set(self.occupied_cells())
        allowed.add(start)

        # Precompute row & col adjacency among allowed cells
        rows = defaultdict(list)
        cols = defaultdict(list)
        for (i, j) in allowed:
            rows[i].append((i, j))
            cols[j].append((i, j))

        # We need a cycle of even length >=4
        # We'll search for a path that starts at start and returns to it, alternating row/col moves.
        def dfs(path, visited_edges, expect_row_move):
            cur = path[-1]
            if len(path) >= 4 and cur == start and expect_row_move is None:
                return path[:]  # closed loop found
            i, j = cur
            # Next moves: if expecting a row move, move to other cells in same row; else same col
            if expect_row_move:
                neighbors = [cell for cell in rows[i] if cell != cur]
            else:
                neighbors = [cell for cell in cols[j] if cell != cur]

            for nb in neighbors:
                edge = tuple(sorted([cur, nb]))
                # avoid repeating same edge in same direction
                if edge in visited_edges:
                    continue
                # append
                visited_edges.add(edge)
                path.append(nb)
                # next we flip expectation: from row go to col and vice versa.
                next_expect = not expect_row_move
                # If we returned to start, set expect_row_move=None to check closing condition
                found = None
                if nb == start and len(path) >= 4:
                    # closed path; ensure alternating moves valid -> return
                    found = dfs(path, visited_edges, None)
                else:
                    found = dfs(path, visited_edges, next_expect)
                if found:
                    return found
                # backtrack
                path.pop()
                visited_edges.remove(edge)
            return None

        # Start by trying both possible first move orientations: row or col
        for first_row in (True, False):
            path = [start]
            visited = set()
            res = dfs(path, visited, first_row)
            if res:
                # ensure loop uses unique positions and alternates; return the cycle
                # make it start at start and be circular
                # If it ends with start, good
                if res[0] == start:
                    return res
        return None

    def apply_loop_adjustment(self, cycle):
        """
        Given a cycle (list of cells) that alternates and is closed (last==first),
        mark + on even positions (0,2,..) and - on odd positions.
        Find theta = minimum allocation on '-' positions, subtract/add accordingly.
        Remove zero allocations (and unmark basic if becomes zero).
        """
        if cycle is None:
            raise RuntimeError("No loop provided")
        # Make sure cycle is circular (starts and ends same)
        if cycle[0] != cycle[-1]:
            cycle = cycle + [cycle[0]]

        # Build sign map: + on even indices, - on odd indices (0-based)
        signs = {}
        for idx, cell in enumerate(cycle[:-1]):  # exclude final repeated start
            signs[cell] = '+' if (idx % 2 == 0) else '-'

        # Determine theta = min alloc among '-' positions (exclude EPS-only)
        minus_cells = [cell for cell, s in signs.items() if s == '-']
        theta = float('inf')
        for (i, j) in minus_cells:
            theta = min(theta, self.alloc[i, j])
        if theta == float('inf'):
            theta = 0.0

        # Apply adjustments
        for cell, s in signs.items():
            i, j = cell
            if s == '+':
                self.alloc[i, j] += theta
                self.basic[i, j] = True
            else:
                self.alloc[i, j] -= theta
                # small negative numerical safety
                if self.alloc[i, j] <= EPS:
                    # remove from basis
                    self.alloc[i, j] = 0.0
                    self.basic[i, j] = False

        return theta, signs

    def apply_modi(self, max_iterations=50, verbose=True):
        """
        Apply MODI method iteratively until optimal (all deltas >= 0) or max_iterations reached.
        Prints detailed steps.
        """
        for iteration in range(1, max_iterations+1):
            print(f"\n--- MODI Iteration {iteration} ---")
            # ensure non-degenerate basis
            self.ensure_non_degenerate()
            self.print_state(title=f"Before MODI iteration {iteration}")

            # compute u and v
            u, v = self.compute_uv()
            print("Step: Compute potentials u (rows) and v (cols):")
            for idx in range(self.m):
                print(f"  u[{idx}] = {u[idx]}")
            for jdx in range(self.n):
                print(f"  v[{jdx}] = {v[jdx]}")

            # compute deltas
            delta = self.compute_delta(u, v)
            print("\nStep: Compute delta(i,j) = c(i,j) - (u_i + v_j) for all non-basic cells:")
            any_negative = False
            for i in range(self.m):
                row_vals = []
                for j in range(self.n):
                    val = delta[i, j]
                    if val is None:
                        row_vals.append("   -   ")
                    else:
                        row_vals.append(f"{val:8.3f}")
                        if val < 0:
                            any_negative = True
                    # print per row later
                print("  row", i, ":", row_vals)

            if not any_negative:
                print("\nAll Δ >= 0 -> current solution is optimal.")
                break

            # select most negative delta
            chosen = self.find_most_negative_delta(delta)
            if chosen is None:
                print("No valid negative delta found (possible disconnected potential) -- stopping.")
                break
            ei, ej, dval = chosen
            print(f"\nMost negative Δ at cell ({ei},{ej}) with Δ = {dval:.6f}. This cell will enter the basis.")

            # find loop (closed path)
            print("Constructing closed loop (alternating horiz/vert) using current basic cells + entering cell...")
            cycle = self.find_cycle((ei, ej))
            if cycle is None:
                print("Failed to find a cycle. This should not happen in correct basis construction.")
                break

            # ensure cycle printed nicely
            print("Found cycle (ordered):")
            cyc_print = " -> ".join([f"({i},{j})" for (i, j) in cycle])
            print("  ", cyc_print)

            # apply adjustments along loop
            theta, signs = self.apply_loop_adjustment(cycle)
            print(f"\nTheta (minimum on negative positions in loop) = {theta}")
            print("Apply adjustments along loop ( + adds, - subtracts ):")
            for (cell, s) in signs.items():
                i, j = cell
                print(f"  cell {cell} sign {s} new alloc {self.alloc[i,j]:.6f}")

            # print new state
            self.print_state(title=f"After adjusting along loop (iteration {iteration})")

        else:
            print("Reached max iterations without achieving optimality.")

class VAG:
    """
    Vogel's Approximation (VAG) for initial feasible solution.
    The class will fill tp.alloc and tp.basic and reduce tp.supply and tp.demand accordingly.
    """

    @staticmethod
    def _row_penalties(cost, supply_mask, demand_mask):
        # penalty = difference between two smallest costs in that row among available columns
        m, n = cost.shape
        penalties = [None]*m
        for i in range(m):
            avail = [cost[i, j] for j in range(n) if demand_mask[j]]
            if len(avail) >= 2:
                s = sorted(avail)
                penalties[i] = s[1] - s[0]
            elif len(avail) == 1:
                penalties[i] = avail[0]  # or large
            else:
                penalties[i] = -1  # no columns left
        return penalties

    @staticmethod
    def _col_penalties(cost, supply_mask, demand_mask):
        m, n = cost.shape
        penalties = [None]*n
        for j in range(n):
            avail = [cost[i, j] for i in range(m) if supply_mask[i]]
            if len(avail) >= 2:
                s = sorted(avail)
                penalties[j] = s[1] - s[0]
            elif len(avail) == 1:
                penalties[j] = avail[0]
            else:
                penalties[j] = -1
        return penalties

    @staticmethod
    def solve(tp: TransportProblem, verbose=True):
        """
        Apply Vogel's Approximation to fill initial basic feasible solution.
        This updates tp.alloc, tp.basic, tp.supply, tp.demand.
        """
        m, n = tp.m, tp.n
        supply = tp.supply
        demand = tp.demand
        cost = tp.cost

        supply_mask = [True]*m
        demand_mask = [True]*n

        # Reset allocations
        tp.alloc[:] = 0.0
        tp.basic[:] = False

        step = 0
        while any(supply_mask) and any(demand_mask):
            step += 1
            # compute penalties
            row_pen = VAG._row_penalties(cost, supply_mask, demand_mask)
            col_pen = VAG._col_penalties(cost, supply_mask, demand_mask)
            # find max penalty
            best_row = max(range(m), key=lambda i: row_pen[i])
            best_col = max(range(n), key=lambda j: col_pen[j])
            if row_pen[best_row] >= col_pen[best_col]:
                # choose row
                i = best_row
                # select cheapest available column j
                j_candidates = [j for j in range(n) if demand_mask[j]]
                j = min(j_candidates, key=lambda jj: cost[i, jj])
                reason = f"Row {i} chosen (penalty {row_pen[i]:.3f})."
            else:
                j = best_col
                i_candidates = [i for i in range(m) if supply_mask[i]]
                i = min(i_candidates, key=lambda ii: cost[ii, j])
                reason = f"Col {j} chosen (penalty {col_pen[j]:.3f})."

            # allocate
            qty = min(supply[i], demand[j])
            tp.alloc[i, j] += qty
            tp.basic[i, j] = True
            supply[i] -= qty
            demand[j] -= qty

            if verbose:
                print(f"Vogel step {step}: {reason} selected cell ({i},{j}) with cost {cost[i,j]:.3f}.")
                print(f"  Allocate {qty:.3f} to cell ({i},{j}).")
                print(f"  New supply row {i} = {supply[i]:.3f}, demand col {j} = {demand[j]:.3f}\n")

            # if row exhausted mark supply_mask false
            if abs(supply[i]) < 1e-9:
                supply_mask[i] = False
            # if col exhausted
            if abs(demand[j]) < 1e-9:
                demand_mask[j] = False

        # after VAG, restore tp.supply and tp.demand to remaining (they should be zeroed)
        tp.supply = supply
        tp.demand = demand

        # Fix degeneracy if basis less than m+n-1
        tp.ensure_non_degenerate()
        if verbose:
            print("Initial BFS (Vogel) completed.")
            tp.print_state(title="Initial BFS after Vogel (before MODI)")

if __name__ == "__main__":
    # Example usage:
    # Cost matrix (minimization). If you want maximize, set type='max'.
    C = [
        [19, 30, 50, 10],
        [70, 30, 40, 60],
        [40,  8, 70, 20]
    ]
    supply = [7, 9, 18]
    demand = [5, 8, 7, 14]

    tp = TransportProblem(C, type='min', supply=supply, demand=demand)
    print("---- Running Vogel's Approximation to get initial BFS ----")
    VAG.solve(tp, verbose=True)

    print("\n---- Running MODI optimization ----")
    tp.apply_modi(verbose=True)
    print("\nFinal solution:")
    tp.print_state(title="Final allocations (after MODI)")
