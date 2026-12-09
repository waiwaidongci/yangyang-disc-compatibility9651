-- Lineage for the reviewed audit: the request that was queued, the parameters
-- that actually produced the score, the review protocol and the certified
-- digest of the report.  Existing rows keep NULL until their next audit run.
ALTER TABLE runs
    ADD COLUMN effective_parameters jsonb,
    ADD COLUMN review_protocol text,
    ADD COLUMN selected_penalty double precision,
    ADD COLUMN report_sha256 text;

ALTER TABLE reviews ADD COLUMN report_sha256 text;

CREATE INDEX runs_lineage_digest ON runs (dataset_id, report_sha256);
