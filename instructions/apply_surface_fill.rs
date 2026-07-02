//! `apply_surface_fill` (disc `0x007F`) — the maker-surface position fold.
//!
//! ## What it does
//!
//! `settle_perp_batch_lc` (0x007E) freezes each maker surface's per-(surface,batch) cleared share into a
//! [`SurfaceFillReceiptPda`] (status `Settled`; `share_lots` / `fill_side` / `pc1` / `surface_seq`). This
//! handler reads that frozen share and folds it into the maker's [`PerpPositionPda`] net position:
//!   1. **BOUND frame** — read `bound_epoch_seq` + `bound_risk_config_hash` from the
//!      [`BatchEpochBindPda`], re-derive the bound [`RiskEpochPda`] (address-pinned), and require its
//!      `risk_config_hash == bound_risk_config_hash`. The fold books at the BOUND band (`bound_lo`/Fmax),
//!      **NOT** the maker's CURRENT account config — a stale-renewal guard against booking a fill at a
//!      band the maker has since rolled past. `fill_price = forward_price_at_limit_tick(bound_lo·tick_size, pc1, tick_size)`.
//!   2. **signed fold** — `signed_fill = (fill_side == Ask ? −1 : +1) · share_lots`; reuse the
//!      `apply_perp_fill` pure kernels `update_position` / `e_epoch_from_notional` / `open_interest_step`.
//!   3. **CHOICE-1 mint** — the position reserve goes `reserved_old → E_after`, sourced from the maker's
//!      `free_collateral` by the DELTA: `mint = E_after − reserved_old` ⇒ `free −= mint ; locked += mint`
//!      (or, if `E_after < reserved_old`, release the surplus `free += ; locked −=`). Checked BOTH signs.
//!      This is NOT `apply_perp_fill`'s release-from-order-escrow (a surface has no order escrow). The
//!      surface's `reserved_wcl_atoms` stays WHOLE in `locked` until the sibling `release_surface_reserve`
//!      (0x0080) returns it — the two reserve terms are INDEPENDENT odometer contributions (no atom
//!      double-counted; the alternative "release the whole surface reserve on every fold" is provably
//!      insolvent under partial fills).
//!   4. **latch** — receipt `Settled → Folded` (a 2nd fold sees `Folded ≠ Settled` ⇒ rejected; no
//!      double-fold mints unbacked maker OI). Permissionless cranker; owner-seed-bound. NO token CPI.
//!
//! Solvency: the fold MINTS the reserve from `free` (the maker's own collateral) and folds the signed
//! share at the bound frame, so `Σf=0` is preserved and `locked == Σ reserved` holds after the fold. The
//! per-position floor `locked_after >= E_after` is enforced as a backstop.

use crate::instructions::submit_order::forward_price_at_limit_tick;
use crate::pda::{
    SEED_LABEL_BATCH_EPOCH_BIND, SEED_LABEL_FUNDING_STATE, SEED_LABEL_PARAMETRIC_SURFACE,
    SEED_LABEL_PERP_MARKET, SEED_LABEL_PERP_POSITION, SEED_LABEL_RISK_EPOCH,
    SEED_LABEL_SURFACE_FILL_RECEIPT, SEED_LABEL_UNIFIED_RISK_ACCOUNT,
};
use crate::perp::{
    e_epoch_from_notional, open_interest_step, update_position, EngineKind, OiStepError,
};
use crate::state::batch_epoch_bind::{BatchEpochBindPda, BatchEpochBindStatus};
use crate::state::funding_state::{FundingStatePda, FundingStateStatus};
use crate::state::parametric_liquidity_surface::ParametricLiquiditySurfacePda;
use crate::state::perp_market::{PerpMarketPda, PerpMarketStatus};
use crate::state::perp_position::{PerpPositionPda, PerpPositionStatus, PERP_POSITION_PDA_SPACE};
use crate::state::risk_epoch::RiskEpochPda;
use crate::state::surface_fill_receipt::{
    choice1_fold_reserve_delta, surface_fold_admits, SurfaceFillReceiptPda,
    SurfaceFillReceiptStatus, SurfaceFillSide,
};
use crate::state::unified_risk_account::{RiskAccountStatus, UnifiedRiskAccountPda};
use anchor_lang::prelude::*;

/// Call descriptor for `apply_surface_fill`. Borsh wire = 32 + 8 + 32 + 32 + 2 = **106 bytes**.
#[derive(AnchorSerialize, AnchorDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct ApplySurfaceFillDescriptor {
    /// The perp market (`PerpMarketPda.market_id`; the market/epoch/funding/position/surface PDA seeds).
    pub market_id: [u8; 32],
    /// The market_id-keyed batch whose settle wrote the `SurfaceFillReceiptPda`.
    pub batch_slot: u64,
    /// The maker (surface owner; the `PerpPositionPda` + `UnifiedRiskAccountPda` seed). Cross-checked
    /// `== maker_risk_account.owner` + (via the surface seed) the surface's `maker_risk_account`.
    pub maker_owner: Pubkey,
    /// The market settlement mint (the `UnifiedRiskAccountPda` seed). Validated `== perp_market.settlement_mint`.
    pub settlement_mint: Pubkey,
    /// The surface policy id (the `ParametricLiquiditySurfacePda` seed-3). Selects WHICH maker surface.
    pub surface_policy_id: u16,
}

/// Anchor account context for `apply_surface_fill`.
#[derive(Accounts)]
#[instruction(descriptor: ApplySurfaceFillDescriptor)]
pub struct ApplySurfaceFill<'info> {
    /// PERMISSIONLESS cranker (pays the `PerpPositionPda` rent on the maker's first fill). The position is
    /// maker-owner-seed-bound, so the cranker cannot redirect it.
    #[account(mut)]
    pub cranker: Signer<'info>,

    /// The per-market `PerpMarketPda` (mut — writes `open_interest_*` per the OI step; supplies
    /// `contract_size` + `tick_size` + `settlement_mint` + the OI cap/counters). Active + RollingPerp.
    #[account(
        mut,
        seeds = [SEED_LABEL_PERP_MARKET, descriptor.market_id.as_ref()],
        bump,
    )]
    pub perp_market: AccountLoader<'info, PerpMarketPda>,

    /// The per-(market_id, batch_slot) single-epoch bind (read-only; the BOUND frame source —
    /// `bound_epoch_seq` + `bound_risk_config_hash`). Status `Bound`.
    #[account(
        seeds = [
            SEED_LABEL_BATCH_EPOCH_BIND,
            descriptor.market_id.as_ref(),
            &descriptor.batch_slot.to_le_bytes(),
        ],
        bump,
    )]
    pub batch_epoch_bind: AccountLoader<'info, BatchEpochBindPda>,

    /// The BOUND epoch — the batch's pinned frame (read-only). In-handler address-validated against
    /// `batch_epoch_bind.bound_epoch_seq` + `risk_config_hash == bound_risk_config_hash` (the BOUND-frame
    /// pin) — NOT Anchor-seeded (the seq is a FIELD of another account, not a descriptor arg).
    /// `RiskEpochPda` band params are immutable once derived, so the bound epoch need NOT be Active.
    pub bound_epoch: AccountLoader<'info, RiskEpochPda>,

    /// The maker's `UnifiedRiskAccountPda` (mut — CHOICE-1: `free ⇄ locked` by the reserve delta). Active.
    #[account(
        mut,
        seeds = [
            SEED_LABEL_UNIFIED_RISK_ACCOUNT,
            descriptor.maker_owner.as_ref(),
            descriptor.settlement_mint.as_ref(),
        ],
        bump,
    )]
    pub maker_risk_account: AccountLoader<'info, UnifiedRiskAccountPda>,

    /// The maker surface (read-only; supplies `surface_seq` for the re-post provenance gate). Seed-bound
    /// to (market_id, maker_risk_account, surface_policy_id).
    #[account(
        seeds = [
            SEED_LABEL_PARAMETRIC_SURFACE,
            descriptor.market_id.as_ref(),
            maker_risk_account.key().as_ref(),
            &descriptor.surface_policy_id.to_le_bytes(),
        ],
        bump,
    )]
    pub surface: AccountLoader<'info, ParametricLiquiditySurfacePda>,

    /// The per-(market, batch_slot, surface) receipt-at-settle record (mut — latched `Settled → Folded`).
    /// Seed-bound to the surface key (so it can only be the receipt for THIS surface's share).
    #[account(
        mut,
        seeds = [
            SEED_LABEL_SURFACE_FILL_RECEIPT,
            descriptor.market_id.as_ref(),
            &descriptor.batch_slot.to_le_bytes(),
            surface.key().as_ref(),
        ],
        bump,
    )]
    pub surface_fill_receipt: AccountLoader<'info, SurfaceFillReceiptPda>,

    /// The maker's per-(market, owner) net position (`init_if_needed` — the maker's first fill creates it).
    #[account(
        init_if_needed,
        payer = cranker,
        space = PERP_POSITION_PDA_SPACE,
        seeds = [SEED_LABEL_PERP_POSITION, descriptor.market_id.as_ref(), descriptor.maker_owner.as_ref()],
        bump,
    )]
    pub maker_perp_position: AccountLoader<'info, PerpPositionPda>,

    /// The per-market `FundingStatePda` (read-only; the funding-index snapshot for the folded position).
    #[account(
        seeds = [SEED_LABEL_FUNDING_STATE, descriptor.market_id.as_ref()],
        bump,
    )]
    pub funding_state: AccountLoader<'info, FundingStatePda>,

    /// Required by `init_if_needed`.
    pub system_program: Program<'info, System>,
}

/// Typed error variants for `apply_surface_fill`.
#[error_code]
pub enum ApplySurfaceFillError {
    /// The `SurfaceFillReceiptPda` is not `Settled` (invalid byte / already `Folded` / `Uninit`) —
    /// fail-closed (the double-fold guard; a 2nd fold sees `Folded` here and is rejected).
    #[msg("Surface fill receipt is not Settled (already folded / not yet settled)")]
    ReceiptNotSettled,
    /// The receipt's identity (`market_id` / `batch_slot` / `surface`) disagrees with the descriptor /
    /// surface — fail-closed.
    #[msg("Surface fill receipt binding (market_id / batch_slot / surface) mismatch")]
    ReceiptBindingMismatch,
    /// The receipt's `fill_side` byte is not a valid `SurfaceFillSide` (0=Bid / 1=Ask) — fail-closed.
    #[msg("Surface fill receipt fill_side byte is invalid (must be 0=Bid or 1=Ask)")]
    InvalidFillSide,
    /// `receipt.share_lots == 0` — nothing to fold (settle only writes a receipt for a share > 0, so this
    /// is a defensive guard).
    #[msg("Surface fill receipt has no share to fold (share_lots == 0)")]
    NoShareToFold,
    /// The live surface's `surface_seq` does not equal the receipt's `surface_seq` (the surface re-posted /
    /// was replaced between settle and fold) — fail-closed (a stale receipt would fold a different frame).
    #[msg("Surface re-posted since settle (surface_seq mismatch) — stale receipt")]
    SurfaceSeqMismatch,
    /// The surface's identity (`maker_risk_account` / `market_id`) disagrees — fail-closed.
    #[msg("Surface binding (maker_risk_account / market_id) mismatch")]
    SurfaceBindingMismatch,
    /// The `BatchEpochBindPda` identity / status is invalid (not `Bound`, or market_id/batch_slot
    /// mismatch) — fail-closed.
    #[msg("BatchEpochBindPda identity / status mismatch (not Bound)")]
    BatchEpochBindMismatch,
    /// The passed `bound_epoch` address does not match `find_program_address([risk_epoch, market_id,
    /// bound_epoch_seq])`, OR its `risk_config_hash != bound_risk_config_hash` (the BOUND-frame pin) —
    /// fail-closed.
    #[msg("Bound epoch address / risk_config_hash does not match the batch's bound frame")]
    BoundEpochMismatch,
    /// `PerpMarketPda` not Active / not RollingPerp / settlement_mint mismatch.
    #[msg("Perp market is not Active RollingPerp / settlement_mint mismatch")]
    MarketInvalid,
    /// `FundingStatePda` not Active.
    #[msg("Funding state is not Active")]
    FundingStateNotActive,
    /// The maker `UnifiedRiskAccountPda` owner / status is invalid (not Active, or owner mismatch).
    #[msg("Maker risk account binding / owner / status invalid")]
    MakerAccountInvalid,
    /// `PerpPositionPda` market_id / owner binding mismatch (cross-position guard).
    #[msg("Maker PerpPositionPda binding mismatch")]
    PositionBindingMismatch,
    /// A price-lattice / WCL arithmetic step overflowed or the band is empty — fail-closed.
    #[msg("Price-lattice / WCL arithmetic failed (overflow / empty band)")]
    ArithmeticFailed,
    /// The clearing `fill_price` is outside the BOUND epoch band `[lo_price, hi_price]` — fail-closed.
    #[msg("Clearing fill_price is outside the bound epoch band")]
    FillPriceOutOfBand,
    /// CHOICE-1: the maker's `free_collateral` cannot cover the minted reserve delta `E_after −
    /// reserved_old` (the maker is over-committed; e.g. `reserved_wcl` still locks its free). Fail-closed
    /// (the maker must `release_surface_reserve` / deposit before this fold can mint).
    #[msg("Insufficient free_collateral to mint the surface-fold reserve (CHOICE-1)")]
    InsufficientFreeForFold,
    /// The per-position floor `locked_after < E_after` (an odometer drift) — fail-closed backstop.
    #[msg("Post-fold locked floor < E_after (odometer drift backstop)")]
    PostFoldUndercollateralized,
    /// The maker fold's risk-increasing side would push OI past `open_interest_cap` — fail-closed (NO
    /// state write; the surface's reserved_wcl stays locked, a follow-on liveness path resolves it).
    #[msg("Open-interest cap would be exceeded by this surface fold")]
    OpenInterestCapExceeded,
}

/// Anchor `#[program]`-callable entry point.
pub fn handler(
    ctx: Context<ApplySurfaceFill>,
    descriptor: ApplySurfaceFillDescriptor,
) -> Result<()> {
    // ---- G1: receipt Settled + identity; read the frozen share / side / pc1 / provenance --------
    let (share_lots, fill_side_byte, pc1, receipt_surface_seq) = {
        let r = ctx.accounts.surface_fill_receipt.load()?;
        let status = SurfaceFillReceiptStatus::try_from(r.status)
            .map_err(|_| error!(ApplySurfaceFillError::ReceiptNotSettled))?;
        require!(
            surface_fold_admits(status),
            ApplySurfaceFillError::ReceiptNotSettled
        );
        require!(
            r.market_id == descriptor.market_id,
            ApplySurfaceFillError::ReceiptBindingMismatch
        );
        let bslot: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(r.batch_slot)) };
        require!(
            bslot == descriptor.batch_slot,
            ApplySurfaceFillError::ReceiptBindingMismatch
        );
        require_keys_eq!(
            r.surface,
            ctx.accounts.surface.key(),
            ApplySurfaceFillError::ReceiptBindingMismatch
        );
        let share: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(r.share_lots)) };
        let pc: u32 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(r.pc1)) };
        let sseq: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(r.surface_seq)) };
        (share, r.fill_side, pc, sseq)
    };
    require!(share_lots > 0, ApplySurfaceFillError::NoShareToFold);
    let fill_side = SurfaceFillSide::try_from(fill_side_byte)
        .map_err(|_| error!(ApplySurfaceFillError::InvalidFillSide))?;

    // ---- G1b: surface provenance — surface_seq must still match (no re-post since settle) --------
    {
        let s = ctx.accounts.surface.load()?;
        require_keys_eq!(
            s.maker_risk_account,
            ctx.accounts.maker_risk_account.key(),
            ApplySurfaceFillError::SurfaceBindingMismatch
        );
        require!(
            s.market_id == descriptor.market_id,
            ApplySurfaceFillError::SurfaceBindingMismatch
        );
        let sseq: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(s.surface_seq)) };
        require!(
            sseq == receipt_surface_seq,
            ApplySurfaceFillError::SurfaceSeqMismatch
        );
    }

    // ---- G2: batch_epoch_bind Bound + identity; read the BOUND frame handle ----------------------
    let (bound_epoch_seq, bound_rch) = {
        let b = ctx.accounts.batch_epoch_bind.load()?;
        let status = BatchEpochBindStatus::try_from(b.status)
            .map_err(|_| error!(ApplySurfaceFillError::BatchEpochBindMismatch))?;
        require!(
            status == BatchEpochBindStatus::Bound,
            ApplySurfaceFillError::BatchEpochBindMismatch
        );
        require!(
            b.market_id == descriptor.market_id,
            ApplySurfaceFillError::BatchEpochBindMismatch
        );
        let bslot: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(b.batch_slot)) };
        require!(
            bslot == descriptor.batch_slot,
            ApplySurfaceFillError::BatchEpochBindMismatch
        );
        let bseq: u64 =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(b.bound_epoch_seq)) };
        (bseq, b.bound_risk_config_hash)
    };

    // ---- G2b: the BOUND epoch — address-pin to bound_epoch_seq + risk_config_hash == bound (the
    // band params are immutable once derived, so NOT Active-gated) --------------------------------
    let (bound_lo, bound_hi, bound_fcap) = {
        let (bound_epoch_pda, _) = Pubkey::find_program_address(
            &[
                SEED_LABEL_RISK_EPOCH,
                descriptor.market_id.as_ref(),
                &bound_epoch_seq.to_le_bytes(),
            ],
            ctx.program_id,
        );
        require_keys_eq!(
            ctx.accounts.bound_epoch.key(),
            bound_epoch_pda,
            ApplySurfaceFillError::BoundEpochMismatch
        );
        let e = ctx.accounts.bound_epoch.load()?;
        require!(
            e.market_id == descriptor.market_id,
            ApplySurfaceFillError::BoundEpochMismatch
        );
        // The fold books at the band this batch was pinned to, NOT the maker's CURRENT account
        // config (which may have renewed since).
        require!(
            e.risk_config_hash == bound_rch,
            ApplySurfaceFillError::BoundEpochMismatch
        );
        let lo: crate::types::SignedTick =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(e.lo_tick)) };
        let hi: crate::types::SignedTick =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(e.hi_tick)) };
        let fcap: u64 =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(e.max_funding_rate)) };
        (lo.0, hi.0, fcap)
    };

    // ---- G3: market Active + RollingPerp; cs + tick_size + mint + OI counters/cap ----------------
    let (contract_size, tick_size, market_mint, oi_cap, oi_long, oi_short) = {
        let m = ctx.accounts.perp_market.load()?;
        let status = PerpMarketStatus::try_from(m.status)
            .map_err(|_| error!(ApplySurfaceFillError::MarketInvalid))?;
        // The maker-surface fold admits Halted so a governance-frozen market can still fold a
        // Settled SurfaceFillReceiptPda and release the maker's reserved_wcl — otherwise a Settled
        // receipt written under Halted could never be consumed, permanently stranding the maker's
        // reserve. Surface intake (update_parametric_surface) stays Active-only, so no new surface
        // liquidity is admitted under Halted; the fold only realizes an already-Active-posted fill.
        require!(
            matches!(status, PerpMarketStatus::Active | PerpMarketStatus::Halted),
            ApplySurfaceFillError::MarketInvalid
        );
        let engine = EngineKind::try_from(m.engine_kind)
            .map_err(|_| error!(ApplySurfaceFillError::MarketInvalid))?;
        require!(
            engine == EngineKind::RollingPerp,
            ApplySurfaceFillError::MarketInvalid
        );
        let cs: crate::types::MintAmount =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(m.contract_size)) };
        let ts: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(m.tick_size)) };
        let cap: u64 =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(m.open_interest_cap)) };
        let oil: u64 =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(m.open_interest_long)) };
        let ois: u64 =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(m.open_interest_short)) };
        (cs.0, ts, m.settlement_mint, cap, oil, ois)
    };
    require_keys_eq!(
        descriptor.settlement_mint,
        market_mint,
        ApplySurfaceFillError::MarketInvalid
    );

    // ---- G4: funding state Active; read the funding-index snapshot -------------------------------
    let funding_index: crate::types::SignedAtoms = {
        let f = ctx.accounts.funding_state.load()?;
        let status = FundingStateStatus::try_from(f.status)
            .map_err(|_| error!(ApplySurfaceFillError::FundingStateNotActive))?;
        require!(
            status == FundingStateStatus::Active,
            ApplySurfaceFillError::FundingStateNotActive
        );
        unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(f.cumulative_funding_index)) }
    };

    // ---- G5: maker risk account Active + owner; read free + locked -------------------------------
    // NOTE: NO `risk_config_hash == bound` check here — the fold keys on the BOUND epoch (G2b), NOT
    // the maker's live account config (the maker may have renewed since settle).
    let (free_before, locked_epoch_collateral): (u128, u128) = {
        let a = ctx.accounts.maker_risk_account.load()?;
        require!(
            a.owner == descriptor.maker_owner,
            ApplySurfaceFillError::MakerAccountInvalid
        );
        require_keys_eq!(
            a.settlement_mint,
            market_mint,
            ApplySurfaceFillError::MakerAccountInvalid
        );
        let status = RiskAccountStatus::try_from(a.status)
            .map_err(|_| error!(ApplySurfaceFillError::MakerAccountInvalid))?;
        require!(
            status == RiskAccountStatus::Active,
            ApplySurfaceFillError::MakerAccountInvalid
        );
        let free: crate::types::Atoms =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(a.free_collateral)) };
        let locked: crate::types::Atoms =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(a.locked_epoch_collateral)) };
        (free.0, locked.0)
    };

    // ---- compute the fill price (BOUND frame) + the signed fold ----------------------------------
    let tick_size_i128 = tick_size as i128;
    let lo_price = (bound_lo as i128)
        .checked_mul(tick_size_i128)
        .ok_or(error!(ApplySurfaceFillError::ArithmeticFailed))?;
    let hi_price = (bound_hi as i128)
        .checked_mul(tick_size_i128)
        .ok_or(error!(ApplySurfaceFillError::ArithmeticFailed))?;
    let fill_price = forward_price_at_limit_tick(lo_price, pc1, tick_size as u128)
        .ok_or(error!(ApplySurfaceFillError::ArithmeticFailed))?;
    require!(
        lo_price <= fill_price && fill_price <= hi_price,
        ApplySurfaceFillError::FillPriceOutOfBand
    );
    // signed_fill = +share (Bid ⇒ surfaces bought ⇒ maker long) / −share (Ask ⇒ surfaces sold ⇒ short).
    let share_i64 =
        i64::try_from(share_lots).map_err(|_| error!(ApplySurfaceFillError::ArithmeticFailed))?;
    let signed_fill = match fill_side {
        SurfaceFillSide::Bid => share_i64,
        SurfaceFillSide::Ask => share_i64
            .checked_neg()
            .ok_or(error!(ApplySurfaceFillError::ArithmeticFailed))?,
    };

    // ---- read the OLD maker position (zeroed if init_if_needed just created it) -------------------
    let (old_qty, old_notional, reserved_old, pos_market_ok, pos_owner_ok, pos_fresh) = {
        let p = crate::instructions::load_init_or_mut(&ctx.accounts.maker_perp_position)?;
        let fresh = PerpPositionStatus::try_from(p.status)
            .map(|s| s == PerpPositionStatus::Uninit)
            .unwrap_or(false);
        let market_ok = fresh || p.market_id == descriptor.market_id;
        let owner_ok = fresh || p.owner == descriptor.maker_owner;
        let q: crate::types::SignedQty =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(p.signed_qty)) };
        let pn: i128 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(p.entry_notional)) };
        let r: crate::types::Atoms =
            unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(p.reserved_collateral)) };
        (q.0, pn, r.0, market_ok, owner_ok, fresh)
    };
    require!(
        pos_market_ok && pos_owner_ok,
        ApplySurfaceFillError::PositionBindingMismatch
    );

    let (new_qty, new_notional) = update_position(old_qty, old_notional, signed_fill, fill_price)
        .ok_or(error!(ApplySurfaceFillError::ArithmeticFailed))?;

    // ---- OI step (risk-increasing side fail-closes on cap; risk-reducing always admitted) --------
    let (oi_long_new, oi_short_new) =
        open_interest_step(oi_long, oi_short, oi_cap, old_qty, new_qty).map_err(|e| match e {
            OiStepError::CapExceeded => error!(ApplySurfaceFillError::OpenInterestCapExceeded),
            OiStepError::ArithmeticOverflow => error!(ApplySurfaceFillError::ArithmeticFailed),
        })?;

    // ---- CHOICE-1: the position reserve goes reserved_old -> E_after, MINTED from / released to free
    // (the DELTA; checked BOTH signs). The surface reserved_wcl stays WHOLE (released by 0x0080). ------
    let e_epoch_after = e_epoch_from_notional(
        new_qty,
        new_notional,
        contract_size,
        lo_price,
        hi_price,
        bound_fcap as u128,
    )
    .ok_or(error!(ApplySurfaceFillError::ArithmeticFailed))?;
    // CHOICE-1 odometer delta — the SHARED pure kernel. MINT the increase from free, or release the
    // surplus to free; `None` ⇒ insufficient free / overflow (fail-closed). The surface's `reserved_wcl`
    // is UNTOUCHED here (an INDEPENDENT term, returned WHOLE by `release_surface_reserve` 0x0080).
    let (new_free, new_locked) = choice1_fold_reserve_delta(
        reserved_old,
        e_epoch_after,
        free_before,
        locked_epoch_collateral,
    )
    .ok_or(error!(ApplySurfaceFillError::InsufficientFreeForFold))?;
    // per-position floor: locked (Σ of ALL reserves) after the move still covers THIS position's
    // exact reserve. A violation = odometer drift, fail-closed.
    require!(
        new_locked >= e_epoch_after,
        ApplySurfaceFillError::PostFoldUndercollateralized
    );

    // ---- write the maker position (reserved_collateral = E_after; booked at the BOUND epoch) ------
    let position_bump = ctx.bumps.maker_perp_position;
    {
        let mut p = crate::instructions::load_init_or_mut(&ctx.accounts.maker_perp_position)?;
        p.market_id = descriptor.market_id;
        p.owner = descriptor.maker_owner;
        p.status = u8::from(PerpPositionStatus::Open);
        p.bump = position_bump;
        unsafe {
            core::ptr::write_unaligned(
                core::ptr::addr_of_mut!(p.signed_qty),
                crate::types::SignedQty(new_qty),
            );
            core::ptr::write_unaligned(core::ptr::addr_of_mut!(p.entry_notional), new_notional);
            core::ptr::write_unaligned(core::ptr::addr_of_mut!(p.funding_snapshot), funding_index);
            // the position is booked at the BOUND epoch (the batch's pinned frame).
            core::ptr::write_unaligned(core::ptr::addr_of_mut!(p.last_epoch_seq), bound_epoch_seq);
            core::ptr::write_unaligned(
                core::ptr::addr_of_mut!(p.reserved_collateral),
                crate::types::Atoms(e_epoch_after),
            );
            if pos_fresh {
                core::ptr::write_unaligned(
                    core::ptr::addr_of_mut!(p.pending_profit),
                    crate::types::Atoms(0),
                );
            }
        }
    }

    // ---- write the maker account ledger (free ⇄ locked, CHOICE-1 delta) --------------------------
    {
        let mut a = ctx.accounts.maker_risk_account.load_mut()?;
        unsafe {
            core::ptr::write_unaligned(
                core::ptr::addr_of_mut!(a.free_collateral),
                crate::types::Atoms(new_free),
            );
            core::ptr::write_unaligned(
                core::ptr::addr_of_mut!(a.locked_epoch_collateral),
                crate::types::Atoms(new_locked),
            );
        }
    }

    // ---- latch the receipt Settled -> Folded (the fold-once guard) -------------------------------
    {
        let mut r = ctx.accounts.surface_fill_receipt.load_mut()?;
        r.status = u8::from(SurfaceFillReceiptStatus::Folded);
    }

    // ---- write the new OI counters back into perp_market -----------------------------------------
    {
        let mut m = ctx.accounts.perp_market.load_mut()?;
        unsafe {
            core::ptr::write_unaligned(core::ptr::addr_of_mut!(m.open_interest_long), oi_long_new);
            core::ptr::write_unaligned(
                core::ptr::addr_of_mut!(m.open_interest_short),
                oi_short_new,
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn apply_surface_fill_disc_is_0x007f() {
        assert_eq!(crate::dispatcher_band::DISC_APPLY_SURFACE_FILL, 0x007F);
    }
}
