//! `update_parametric_surface` — the LIVE O(1) maker parametric-surface writer . //!
//! ## What it does (design-lock §3)
//!
//! Maker-(authority-)signed; `init_if_needed` the per-(market, maker-risk-account, surface_policy_id)
//! `ParametricLiquiditySurfacePda`, then OVERWRITE its IMMUTABLE economic terms from the descriptor
//! under fail-closed gates, move any `reserved_wcl_atoms` INCREASE `free_collateral ->
//! locked_epoch_collateral` (a UDSI-monotone reserve; NEVER a release here), and finally compute +
//! store the content-addressed `surface_hash` (design-lock §2). O(1): one seq compare, one reserve
//! delta, one SHA-256 over a fixed 210-byte buffer, one write. NO ladder, NO loop, NO token CPI.
//!
//! ## Why this is sound (UDSI; over-reservation is always safe)
//!
//! The reserve is monotone non-decreasing per surface (`reserved_wcl_atoms` may only increase via this
//! writer; lowering it needs a separate release path, F.2). So `locked_epoch_collateral` only grows,
//! which can only OVER-collateralize the account — `locked >= E_epoch` (the UDSI margin invariant) is
//! preserved. A surface is liquidity ADVERTISEMENT, not a right to create unfunded exposure: the F.2
//! `settle_perp_batch_lc` consumer bounds every surface fill by `reserved_wcl_atoms`-derived capacity
//! (T-RESIDUAL-FILL-BOUNDED-BY-RESERVED-WCL), so an under-reserved surface simply fills less; it can
//! never create unbacked profit. The writer EXTENDS the account odometer with a `Σ surface.reserved_wcl`
//! term (`locked == Σ pos.reserved + Σ open_order.escrow + Σ surface.reserved_wcl`); F.1 only ever ADDS
//! to it (no fill, no release — the settle is DORMANT), so the equality is maintained additively. F.2
//! arms the consume/release legs byte-FROZEN against this layout.
//!
//! ## Legacy lock (UNIFIED_WCL_PERP_ENGINE_V1.md:765)
//!
//! `surface_policy_id == 0` is the reserved standalone-WCL sentinel and is REJECTED here, so a real
//! surface always has a nonzero policy id and the legacy `maker_surface_policy_id == 0` path (a
//! RollingPerp order admitted by standalone ΣWCL; the S13/WCC settle) is byte/behavior-untouched.

use crate::pda::{
 SEED_LABEL_PARAMETRIC_SURFACE, SEED_LABEL_PERP_MARKET, SEED_LABEL_UNIFIED_RISK_ACCOUNT,
};
use crate::perp::EngineKind;
use crate::state::parametric_liquidity_surface::{
 compute_surface_hash, reduce_only_mask_is_valid, side_mask_is_valid,
 ParametricLiquiditySurfacePda, ParametricSurfaceStatus, PARAMETRIC_SURFACE_PDA_SPACE,
 SURFACE_POLICY_ID_RESERVED,
};
use crate::state::perp_market::{PerpMarketPda, PerpMarketStatus};
use crate::state::unified_risk_account::{RiskAccountStatus, UnifiedRiskAccountPda};
use crate::types::Atoms;
use anchor_lang::prelude::*;

/// Argument payload for `update_parametric_surface`. Borsh wire = **168 bytes** (Python plan-time
/// verified): market_id [u8;32] (32) + settlement_mint Pubkey (32) + surface_policy_id u16 (2) +
/// surface_seq u64 (8) + mid_tick i32 (4) + bid_spread_ticks u32 (4) + ask_spread_ticks u32 (4) +
/// slope_bps u32 (4) + inventory_skew_bps i32 (4) + max_base_lots u64 (8) + max_quote_atoms u128 (16) +
/// min_fill_lots u64 (8) + expire_slot u64 (8) + reserved_wcl_atoms u128 (16) +
/// collateral_commitment_atoms u128 (16) + side_mask u8 (1) + reduce_only_mask u8 (1).
#[derive(AnchorSerialize, AnchorDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct UpdateParametricSurfaceDescriptor {
 /// The perp market (== `PerpMarketPda.market_id`; the surface/market PDA seed).
 pub market_id: [u8; 32],
 /// The market's settlement mint (the `UnifiedRiskAccountPda` seed). Validated `==
 /// perp_market.settlement_mint`.
 pub settlement_mint: Pubkey,
 /// Surface policy id (the third surface seed; the `maker_surface_policy_id` the account is admitted
 /// under). MUST be nonzero (`0` is the legacy standalone-WCL sentinel).
 pub surface_policy_id: u16,
 /// Monotone strictly-increasing surface version (`> stored`); anti-replay.
 pub surface_seq: u64,
 /// Surface mid tick (signed price lattice).
 pub mid_tick: i32,
 /// Bid-side spread in ticks (non-negative distance below mid).
 pub bid_spread_ticks: u32,
 /// Ask-side spread in ticks (above mid).
 pub ask_spread_ticks: u32,
 /// Depth-ramp slope (basis points).
 pub slope_bps: u32,
 /// Inventory skew (signed basis points).
 pub inventory_skew_bps: i32,
 /// Max base-lot fill offered this epoch (`> 0`).
 pub max_base_lots: u64,
 /// Max quote-side notional offered this epoch (atoms).
 pub max_quote_atoms: u128,
 /// Minimum fill granularity (`> 0`, `<= max_base_lots`).
 pub min_fill_lots: u64,
 /// Slot after which the surface is stale (`> Clock::slot`).
 pub expire_slot: u64,
 /// Worst-case-loss reserve the surface commits (atoms; monotone non-decreasing per surface — moved
 /// `free -> locked`).
 pub reserved_wcl_atoms: u128,
 /// Collateral the maker advertises as backing (atoms; recorded, `>= reserved_wcl_atoms` sanity).
 pub collateral_commitment_atoms: u128,
 /// Side bitmask (bid/ask; reserved bits fail-closed).
 pub side_mask: u8,
 /// Reduce-only bitmask (F.2 owns the semantics; reserved bits fail-closed).
 pub reduce_only_mask: u8,
}

/// Anchor account context for `update_parametric_surface`.
#[derive(Accounts)]
#[instruction(descriptor: UpdateParametricSurfaceDescriptor)]
pub struct UpdateParametricSurface<'info> {
 /// The maker (the owner of `unified_risk_account`). The reserve debits THIS maker's margin; the
 /// surface + risk account are owner-seed-bound, so this is the only consent (no third party may
 /// post a surface for someone else). `mut` — the rent payer on first init.
 #[account(mut)]
 pub maker: Signer<'info>,

 /// The per-market `PerpMarketPda` (read-only; `Active` + `engine_kind == RollingPerp`). Supplies
 /// the `settlement_mint`.
 #[account(
 seeds = [SEED_LABEL_PERP_MARKET, descriptor.market_id.as_ref()],
 bump,
)]
 pub perp_market: AccountLoader<'info, PerpMarketPda>,

 /// The per-(maker, mint) `UnifiedRiskAccountPda` (mut — the reserve moves `free_collateral ->
 /// locked_epoch_collateral`). Owner-seed-bound to the signer. Its key is the surface's seed-2.
 #[account(
 mut,
 seeds = [
 SEED_LABEL_UNIFIED_RISK_ACCOUNT,
 maker.key().as_ref(),
 descriptor.settlement_mint.as_ref(),
 ],
 bump,
)]
 pub unified_risk_account: AccountLoader<'info, UnifiedRiskAccountPda>,

 /// The maker's parametric surface for this (market, maker, policy). `init_if_needed` — re-postable
 /// with a strictly-newer `surface_seq`. Seed-3 = `surface_policy_id` (nonzero).
 #[account(
 init_if_needed,
 payer = maker,
 space = PARAMETRIC_SURFACE_PDA_SPACE,
 seeds = [
 SEED_LABEL_PARAMETRIC_SURFACE,
 descriptor.market_id.as_ref(),
 unified_risk_account.key().as_ref(),
 &descriptor.surface_policy_id.to_le_bytes(),
 ],
 bump,
)]
 pub surface: AccountLoader<'info, ParametricLiquiditySurfacePda>,

 /// Required by `init_if_needed`.
 pub system_program: Program<'info, System>,
}

/// Typed errors for `update_parametric_surface`.
#[error_code]
pub enum UpdateParametricSurfaceError {
 /// `surface_policy_id == 0` (the legacy standalone-WCL sentinel) — a real surface MUST be nonzero.
 #[msg("surface_policy_id must be nonzero (0 is the legacy standalone-WCL sentinel)")]
 ReservedSurfacePolicyId,
 /// `PerpMarketPda.status != Active` (or invalid byte).
 #[msg("Perp market is not Active")]
 MarketNotActive,
 /// `PerpMarketPda.engine_kind != RollingPerp` — surfaces are RollingPerp-only.
 #[msg("Perp market engine_kind is not RollingPerp")]
 MarketNotRollingPerp,
 /// `descriptor.settlement_mint != perp_market.settlement_mint`.
 #[msg("settlement_mint does not match the perp market")]
 WrongSettlementMint,
 /// `UnifiedRiskAccountPda.owner != signer` OR `settlement_mint` mismatch OR not `Active`.
 #[msg("Unified risk account binding/owner/status invalid")]
 RiskAccountInvalid,
 /// A `side_mask` reserved bit is set, or no side is selected — fail-closed.
 #[msg("Invalid side_mask (no side, or a reserved bit is set)")]
 InvalidSideMask,
 /// A `reduce_only_mask` reserved bit is set — fail-closed.
 #[msg("Invalid reduce_only_mask (a reserved bit is set)")]
 InvalidReduceOnlyMask,
 /// `max_base_lots == 0` or `min_fill_lots == 0` or `min_fill_lots > max_base_lots`.
 #[msg("Invalid lot bounds (max_base_lots/min_fill_lots)")]
 InvalidLotBounds,
 /// `collateral_commitment_atoms < reserved_wcl_atoms` — the advertised backing is below the reserve.
 #[msg("collateral_commitment_atoms is below reserved_wcl_atoms")]
 CommitmentBelowReserve,
 /// `expire_slot <= Clock::slot` — the surface is already expired at post time.
 #[msg("Surface already expired at post time (expire_slot <= clock.slot)")]
 AlreadyExpired,
 /// The on-disk surface status byte is not a declared discriminant (corrupt/forged) — fail-closed.
 #[msg("Invalid surface status byte")]
 InvalidSurfaceStatus,
 /// The surface is `Released` (terminal — its `reserved_wcl_atoms` was returned by
 /// `release_surface_reserve`). Re-posting it would advertise unbacked depth; fail-closed (post a new
 /// surface_policy_id instead).
 #[msg("Surface is Released (terminal); post a new surface_policy_id for fresh liquidity")]
 SurfaceReleased,
 /// On UPDATE, the loaded surface identity (market_id / maker_risk_account / surface_policy_id)
 /// disagrees with the seed-derived values (defense-in-depth beyond the seed binding).
 #[msg("Surface identity cross-pin mismatch")]
 SurfaceIdentityMismatch,
 /// `descriptor.surface_seq <= stored surface_seq` — a stale/equal version is rejected (anti-replay).
 #[msg("Stale surface_seq (must be strictly greater than the stored version)")]
 StaleSurfaceSeq,
 /// `descriptor.reserved_wcl_atoms < stored reserved_wcl_atoms` — the writer never releases reserve
 /// (lower the reserve via a release/cancel path, F.2).
 #[msg("reserved_wcl_atoms may not decrease via the writer")]
 ReserveCannotDecrease,
 /// `free_collateral < Δreserve` — the account cannot cover the reserve increase.
 #[msg("Insufficient free_collateral for the surface reserve increase")]
 InsufficientFreeCollateral,
 /// `locked_epoch_collateral + Δreserve` overflowed `u128` (defensive).
 #[msg("locked_epoch_collateral accumulation overflow")]
 LockedCollateralOverflow,
}

/// Anchor `#[program]`-callable entry point.
pub fn handler(
 ctx: Context<UpdateParametricSurface>,
 descriptor: UpdateParametricSurfaceDescriptor,
) -> Result<()> {
 // ---- G1: surface_policy_id nonzero (legacy sentinel rejected) --------------
 require!(
 descriptor.surface_policy_id != SURFACE_POLICY_ID_RESERVED,
 UpdateParametricSurfaceError::ReservedSurfacePolicyId
);

 // ---- G2: market Active + RollingPerp; read settlement_mint -----------------
 let market_settlement_mint = {
 let m = ctx.accounts.perp_market.load()?;
 let status = PerpMarketStatus::try_from(m.status)
 .map_err(|_| error!(UpdateParametricSurfaceError::MarketNotActive))?;
 require!(
 status == PerpMarketStatus::Active,
 UpdateParametricSurfaceError::MarketNotActive
);
 let engine = EngineKind::try_from(m.engine_kind)
 .map_err(|_| error!(UpdateParametricSurfaceError::MarketNotRollingPerp))?;
 require!(
 engine == EngineKind::RollingPerp,
 UpdateParametricSurfaceError::MarketNotRollingPerp
);
 m.settlement_mint
 };
 require_keys_eq!(
 descriptor.settlement_mint,
 market_settlement_mint,
 UpdateParametricSurfaceError::WrongSettlementMint
);

 // ---- G3: descriptor sanity (band-independent; mid/spread band-validation deferred to F.2) ----
 require!(
 side_mask_is_valid(descriptor.side_mask),
 UpdateParametricSurfaceError::InvalidSideMask
);
 require!(
 reduce_only_mask_is_valid(descriptor.reduce_only_mask),
 UpdateParametricSurfaceError::InvalidReduceOnlyMask
);
 require!(
 descriptor.max_base_lots > 0
 && descriptor.min_fill_lots > 0
 && descriptor.min_fill_lots <= descriptor.max_base_lots,
 UpdateParametricSurfaceError::InvalidLotBounds
);
 require!(
 descriptor.collateral_commitment_atoms >= descriptor.reserved_wcl_atoms,
 UpdateParametricSurfaceError::CommitmentBelowReserve
);
 let clock = Clock::get()?;
 require!(
 descriptor.expire_slot > clock.slot,
 UpdateParametricSurfaceError::AlreadyExpired
);

 let maker_risk_account_key = ctx.accounts.unified_risk_account.key();
 let surface_bump = ctx.bumps.surface;

 // ---- G4: write the surface (identity + terms + content-addressed hash); compute Δreserve -----
 let delta_reserve: u128 = {
 let mut s = crate::instructions::load_init_or_mut(&ctx.accounts.surface)?;

 // Detect a fresh init_if_needed account (zeroed market_id) vs an existing one (cross-pin).
 let stored_market = s.market_id;
 if stored_market == [0u8; 32] {
 // fresh: bind identity (the seed already pins the address; this is the body cross-pin).
 s.maker_risk_account = maker_risk_account_key;
 s.market_id = descriptor.market_id;
 s.bump = surface_bump;
 unsafe {
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.surface_policy_id),
 descriptor.surface_policy_id,
);
 }
 } else {
 // existing: the identity MUST match the seed-derived values (defense-in-depth).
 let stored_policy: u16 =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(s.surface_policy_id)) };
 require!(
 s.market_id == descriptor.market_id
 && s.maker_risk_account == maker_risk_account_key
 && stored_policy == descriptor.surface_policy_id,
 UpdateParametricSurfaceError::SurfaceIdentityMismatch
);
 }

 // Validate the stored status byte (a corrupt/forged byte fails closed even on re-post).
 let stored_status = ParametricSurfaceStatus::try_from(s.status)
 .map_err(|_| error!(UpdateParametricSurfaceError::InvalidSurfaceStatus))?;
 // A `Released` surface is TERMINAL — its `reserved_wcl_atoms` was already returned to
 // the maker by `release_surface_reserve` (0x0080). Re-activating it would advertise unbacked maker
 // depth next batch (the reserve is gone); fail-closed (the maker posts a NEW surface_policy_id for
 // fresh liquidity). A fresh `init_if_needed` account reads `Uninit`, so this never blocks a new post.
 require!(
 stored_status != ParametricSurfaceStatus::Released,
 UpdateParametricSurfaceError::SurfaceReleased
);

 // seq strictly-increasing (anti-replay); fresh stored seq is 0 (zeroed).
 let stored_seq: u64 =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(s.surface_seq)) };
 require!(
 descriptor.surface_seq > stored_seq,
 UpdateParametricSurfaceError::StaleSurfaceSeq
);

 // reserve monotone non-decreasing (the writer never releases); Δ = new - old.
 let stored_reserved: Atoms =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(s.reserved_wcl_atoms)) };
 require!(
 descriptor.reserved_wcl_atoms >= stored_reserved.0,
 UpdateParametricSurfaceError::ReserveCannotDecrease
);
 let delta = descriptor.reserved_wcl_atoms - stored_reserved.0; // safe: new >= old

 // write the IMMUTABLE terms + reset the MUTABLE filled accounting + Active.
 // SAFETY: raw writes into the packed align>1 fields.
 unsafe {
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.max_quote_atoms),
 Atoms(descriptor.max_quote_atoms),
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.collateral_commitment_atoms),
 Atoms(descriptor.collateral_commitment_atoms),
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.reserved_wcl_atoms),
 Atoms(descriptor.reserved_wcl_atoms),
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.surface_seq),
 descriptor.surface_seq,
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.max_base_lots),
 descriptor.max_base_lots,
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.min_fill_lots),
 descriptor.min_fill_lots,
);
 // a new version = a fresh fill budget (MUTABLE; excluded from surface_hash).
 core::ptr::write_unaligned(core::ptr::addr_of_mut!(s.filled_epoch_lots), 0u64);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.expire_slot),
 crate::types::Slot(descriptor.expire_slot),
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.mid_tick),
 crate::types::SignedTick(descriptor.mid_tick),
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.bid_spread_ticks),
 descriptor.bid_spread_ticks,
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.ask_spread_ticks),
 descriptor.ask_spread_ticks,
);
 core::ptr::write_unaligned(core::ptr::addr_of_mut!(s.slope_bps), descriptor.slope_bps);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(s.inventory_skew_bps),
 descriptor.inventory_skew_bps,
);
 }
 s.side_mask = descriptor.side_mask;
 s.reduce_only_mask = descriptor.reduce_only_mask;
 s.status = u8::from(ParametricSurfaceStatus::Active);

 // compute + store the content-addressed surface_hash over the now-written terms (design-lock
 // §2): snapshot the struct (Copy), compute over the masked on-disk bytes, store. The stale
 // surface_hash field in the snapshot is masked to zero before hashing, so it does not matter.
 let snapshot = *s;
 s.surface_hash = compute_surface_hash(&snapshot);

 delta
 };

 // ---- G5: reserve the increase (free -> locked) on the maker's risk account ----
 {
 let mut acct = ctx.accounts.unified_risk_account.load_mut()?;
 require_keys_eq!(
 acct.owner,
 ctx.accounts.maker.key(),
 UpdateParametricSurfaceError::RiskAccountInvalid
);
 require_keys_eq!(
 acct.settlement_mint,
 market_settlement_mint,
 UpdateParametricSurfaceError::RiskAccountInvalid
);
 let status = RiskAccountStatus::try_from(acct.status)
 .map_err(|_| error!(UpdateParametricSurfaceError::RiskAccountInvalid))?;
 require!(
 status == RiskAccountStatus::Active,
 UpdateParametricSurfaceError::RiskAccountInvalid
);

 if delta_reserve > 0 {
 let free: Atoms =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(acct.free_collateral)) };
 let locked: Atoms = unsafe {
 core::ptr::read_unaligned(core::ptr::addr_of!(acct.locked_epoch_collateral))
 };
 require!(
 free.0 >= delta_reserve,
 UpdateParametricSurfaceError::InsufficientFreeCollateral
);
 let new_free = free.0 - delta_reserve; // safe: free >= delta
 let new_locked = locked.0.checked_add(delta_reserve).ok_or(error!(
 UpdateParametricSurfaceError::LockedCollateralOverflow
))?;
 unsafe {
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(acct.free_collateral),
 Atoms(new_free),
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(acct.locked_epoch_collateral),
 Atoms(new_locked),
);
 }
 }
 }

 // ---- G6: emit the L4 replay event -----------------------------------------
 let surface_hash = {
 let s = crate::instructions::load_init_or_mut(&ctx.accounts.surface)?;
 s.surface_hash
 };
 emit!(crate::events::SurfaceUpdated {
 market_id: descriptor.market_id,
 maker_risk_account: maker_risk_account_key,
 surface_policy_id: descriptor.surface_policy_id,
 surface_seq: descriptor.surface_seq,
 reserved_wcl_atoms: descriptor.reserved_wcl_atoms,
 surface_hash,
 });

 Ok(())
}

#[cfg(test)]
mod tests {
 use super::*;

 #[test]
 fn update_parametric_surface_disc_is_0x007d() {
 assert_eq!(
 crate::dispatcher_band::DISC_UPDATE_PARAMETRIC_SURFACE,
 0x007D
);
 }

 #[test]
 fn descriptor_borsh_wire_is_168_bytes() {
 let d = UpdateParametricSurfaceDescriptor {
 market_id: [3u8; 32],
 settlement_mint: Pubkey::new_from_array([4u8; 32]),
 surface_policy_id: 0x00A7,
 surface_seq: 1,
 mid_tick: -5,
 bid_spread_ticks: 2,
 ask_spread_ticks: 3,
 slope_bps: 100,
 inventory_skew_bps: -10,
 max_base_lots: 500,
 max_quote_atoms: 9_000_000,
 min_fill_lots: 5,
 expire_slot: 10_000,
 reserved_wcl_atoms: 2_000_000,
 collateral_commitment_atoms: 3_000_000,
 side_mask: 0b11,
 reduce_only_mask: 0,
 };
 let bytes = borsh::to_vec(&d).unwrap();
 assert_eq!(
 bytes.len(),
 168,
 "32+32+2+8+4+4+4+4+4+8+16+8+8+16+16+1+1 = 168"
);
 }

 #[test]
 fn descriptor_round_trips() {
 let d = UpdateParametricSurfaceDescriptor {
 market_id: [7u8; 32],
 settlement_mint: Pubkey::new_from_array([8u8; 32]),
 surface_policy_id: 1,
 surface_seq: 42,
 mid_tick: 0,
 bid_spread_ticks: 0,
 ask_spread_ticks: 0,
 slope_bps: 0,
 inventory_skew_bps: 0,
 max_base_lots: 1,
 max_quote_atoms: 0,
 min_fill_lots: 1,
 expire_slot: 1,
 reserved_wcl_atoms: 0,
 collateral_commitment_atoms: 0,
 side_mask: 0b01,
 reduce_only_mask: 0b11,
 };
 let back =
 UpdateParametricSurfaceDescriptor::try_from_slice(&borsh::to_vec(&d).unwrap()).unwrap();
 assert_eq!(d, back);
 }
}
