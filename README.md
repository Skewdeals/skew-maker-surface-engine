# Skew Maker Liquidity Surface Engine

A compact quoting primitive for market makers on Skew's perpetual futures engine: instead of reposting many limit orders across a price grid, a maker posts one parametric liquidity surface, and the engine folds its cleared share directly into the maker's net position — collateral-conserving, and released back to the maker when the surface expires, is cancelled, or its reserve is no longer needed.

### Overview

A maker's surface is compact by construction: a parametric description of depth across a price range rather than one order per tick. It settles alongside regular user-user order flow in the same clearing pass, and its cleared share is booked into the maker's position through a two-step fold: a batch-scoped receipt freezes the maker's realized share at settlement, then a separate, permissionless step folds that receipt into the maker's live position and mints the exact collateral delta the fold requires — no more, no less — from the maker's free balance. The surface's own reserved collateral is returned independently once its fills are folded, so the two reserve terms never double-count.

### Scope of this release

This release covers the surface posting/update instruction, the fold instruction, the collateral-release instruction, the surface and receipt account state, and the update event. It depends on the wider perpetual-futures engine (position accounting, epoch-bound margin, the reference firewall) for full context — see the companion perpetual futures engine release for that layer.

### Structure

```
instructions/   update_parametric_surface (post/refresh a maker's surface), apply_surface_fill
                (fold a settled receipt into the maker's position), release_surface_reserve
                (return a surface's collateral once its fills are folded or it's inactive)
state/          ParametricLiquiditySurfacePda (the maker's posted surface) and
                SurfaceFillReceiptPda (the per-batch frozen share a fold consumes)
events/         SurfaceUpdated — emitted whenever a maker's surface is written
```

### License

Business Source License 1.1 (BUSL-1.1). See [`LICENSE`](./LICENSE). You may copy, modify, and use this code for non-production purposes (review, research, integration-building) freely; production use requires a commercial license from Skew Labs until the Change Date (2030-07-02), after which it converts to GPL v2.0 or later.

### Status

Live on Solana devnet. Not yet audited by a third party.

### Links

- Technical whitepaper: see the Skew Technical Whitepaper for the full protocol design, including the parts of the system not covered by this release.
- [skew.deals](https://skew.deals)
