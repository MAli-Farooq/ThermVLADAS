# LYNRED unseen test set (sequences 12 and 14)

311 frames of the official LYNRED `ir_test` split whose recording sequences (12, 14) never occur in the
first 3,000 frames used to train/validate the thermal VLM checkpoints. Sequence-disjoint from all training data.

- 203 day / winter frames (sequence 14), 108 night / summer frames (sequence 12)
- images copied unchanged from `infrared_aligned_tag_captions_base2.0_Model_Updated_Captions/`
- `caption`: original caption (same reference style the models were fine-tuned on)
- `caption_grounded`: caption rebuilt from LYNRED metadata + human boxes (improve_captions.py)
- `counts`: human-box counts used for evaluation; person omitted (unknown) on the 28 frames with crowd boxes
- `counts_full`: all LYNRED classes, incl. person_groups
