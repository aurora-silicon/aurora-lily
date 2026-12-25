use crate::spec::control::{MtpSkipReason, decide_mtp_load};

#[test]
fn idle_mtp_weights_are_skipped_when_disabled_or_superseded_without_breaking_fallback()
{
    // 1. --mtp-drafts 0 skips MTP weights.
    assert_eq!(
        decide_mtp_load(true, false, false, false, None, 131_072, true, false),
        Err(MtpSkipReason::DraftsDisabled)
    );

    // 2. --mtp-drafts 3 without DFlash2 loads MTP normally (non-hybrid).
    assert_eq!(
        decide_mtp_load(true, true, false, false, None, 131_072, true, false),
        Ok(false)
    );

    // 3. --dflash2 with LILY_DFLASH2_HYBRID=0 skips MTP weights.
    assert_eq!(
        decide_mtp_load(true, true, true, false, Some(2048), 131_072, false, false),
        Err(MtpSkipReason::SupersededByDFlash2HybridOff)
    );

    // 4. --dflash2 under a memory limit skips MTP weights.
    assert_eq!(
        decide_mtp_load(true, true, true, true, Some(2048), 131_072, true, false),
        Err(MtpSkipReason::SupersededByDFlash2MemoryLimit)
    );

    // 5. --dflash2 where max_seq fits inside DFlash2's sliding window skips MTP
    //    (HybridDrafter can never trigger when pos <= window).
    assert_eq!(
        decide_mtp_load(true, true, true, false, Some(2048), 2048, true, false),
        Err(MtpSkipReason::SupersededByDFlash2FitsWindow)
    );

    // 6. Explicitly forcing LILY_DFLASH2_HYBRID=1 still loads hybrid MTP even at max_seq <= window.
    assert_eq!(
        decide_mtp_load(true, true, true, false, Some(2048), 2048, true, true),
        Ok(true)
    );

    // 7. Unconstrained --dflash2 with max_seq > window and hybrid enabled keeps MTP fallback.
    assert_eq!(
        decide_mtp_load(true, true, true, false, Some(2048), 32_768, true, false),
        Ok(true)
    );

    // 8. Checkpoint without MTP head always reports NoMtpInCheckpoint.
    assert_eq!(
        decide_mtp_load(false, true, false, false, None, 32_768, true, false),
        Err(MtpSkipReason::NoMtpInCheckpoint)
    );
}
