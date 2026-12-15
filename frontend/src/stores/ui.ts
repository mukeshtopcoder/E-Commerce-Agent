/**
 * Client-only state: what is open, what is filtered.
 *
 * Nothing here is worth persisting or synchronising. If it were, it would
 * belong on the server with everything else that matters.
 */

import { create } from "zustand";

interface UiState {
  panelOpen: boolean;
  traceOpen: boolean;
  category: string | null;
  maxPrice: number | null;
  inStockOnly: boolean;
  search: string;

  togglePanel: () => void;
  toggleTrace: () => void;
  setCategory: (category: string | null) => void;
  setMaxPrice: (price: number | null) => void;
  setInStockOnly: (only: boolean) => void;
  setSearch: (text: string) => void;
  clearFilters: () => void;
}

export const useUi = create<UiState>((set) => ({
  panelOpen: true,
  traceOpen: false,
  category: null,
  maxPrice: null,
  inStockOnly: false,
  search: "",

  togglePanel: () => set((s) => ({ panelOpen: !s.panelOpen })),
  toggleTrace: () => set((s) => ({ traceOpen: !s.traceOpen })),
  setCategory: (category) => set({ category }),
  setMaxPrice: (maxPrice) => set({ maxPrice }),
  setInStockOnly: (inStockOnly) => set({ inStockOnly }),
  setSearch: (search) => set({ search }),
  clearFilters: () =>
    set({ category: null, maxPrice: null, inStockOnly: false, search: "" }),
}));
