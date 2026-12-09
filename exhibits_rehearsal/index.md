# Exhibits (rehearsal run, commit 1229ebb, from final_rehearsal/)

Tables: tables.md (all), tables/*.tex and *.csv. Figures: figures/*.pdf and *.png.

Built: data, main_results, embedding_size, robustness, unseen_activities, open_set, alpha_curve, per_class_scatter, scale, insertion, qualitative

## Notes
- REHEARSAL: the pilot split stands in for the official sets and HAR validation (with 5 activities labelled 'novel') stands in for BU101 and Stanford-40. These numbers are not results.
- qualitative: queries chosen by fixed rules from the per-query AP files (largest V6 − frozen AP gain on clean queries; 90th-percentile gain under gaussian_blur_s3; 90th-percentile gain among novel-class queries; lowest V6 AP). Rankings use the seed-0 SupCon-256 head; the AP shown is the 3-seed average from the scoring run. ✓/✗ and green/red borders mark same/different activity.
- embedding_size: error bars are the SD over 3 training seeds. unseen_activities: error bars are 95% class-stratified bootstrap CIs of the paired gain over frozen DINOv2.
- per_class_scatter: one point per external class; AP averaged over that class's leave-one-out queries.
- insertion: from the W10/W11 development benchmark (index_results/, pilot queries), not the scoring run.
