-- NutriGuard AI: keep the latest analysis of each photo in the review queue.
-- When the same photo is analysed more than once, each analysis is saved separately and its flagged items
-- enter the review queue again. This marks the items of the OLDER analyses as 'duplicate' (nothing is deleted,
-- so the audit trail stays complete). Run in the Neon SQL Editor (database: neondb).
-- First run on 29 Nov 2026: UPDATE 71.

-- 1. Preview: how many pending items belong to an older analysis of the same file
SELECT COUNT(*) FROM extraction_items
WHERE status = 'pending' AND extraction_id IN (
  SELECT e.id FROM extractions e
  WHERE EXISTS (SELECT 1 FROM extractions e2
                WHERE e2.filename = e.filename AND e2.id > e.id));

-- 2. Mark them as duplicates (they leave the pending review queue)
UPDATE extraction_items SET status = 'duplicate'
WHERE status = 'pending' AND extraction_id IN (
  SELECT e.id FROM extractions e
  WHERE EXISTS (SELECT 1 FROM extractions e2
                WHERE e2.filename = e.filename AND e2.id > e.id));
