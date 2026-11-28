"""A job's quality policy follows the scoring version its quote promised (ekido-core#150)."""
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from ekido_core.canonical import document_hash
from ekido_core.quotes import make_quote
from ekido_core.recipes import eval_version_document

from ekido_platform.v1_datasets import recipe_job

NOW = datetime(2026, 11, 29, 10, 0, tzinfo=timezone.utc)
ROWS = [{"attributes": f"name: lamp; colour: amber; size: {i} cm", "description": f"An amber lamp, size {i} cm."} for i in range(40)]


class PolicyFollowsTheQuote(unittest.TestCase):
    def job(self, recipe_id, strip_version=False):
        quote = make_quote(recipe_id=recipe_id, base_model=next(iter(__import__("ekido_core.job_spec", fromlist=["LLM_BASES"]).LLM_BASES)),
                           train_rows=500, test_rows=100, dataset_sha256="b" * 64, now=NOW)
        if strip_version:  # a quote made before the fact check existed
            quote["quality_terms"] = {k: v for k, v in quote["quality_terms"].items() if k != "scoring"}
        columns = {"product-descriptions": ("attributes", "description")}.get(recipe_id, ("text", "label"))
        dataset = SimpleNamespace(sha256="b" * 64, recipe_id=recipe_id, content=self.content(columns), redactions={}, bytes=1000, train_rows=500, test_rows=30)
        return quote, recipe_job(quote, dataset)[1]

    def content(self, columns):
        import json

        rows = [{columns[0]: f"x{i}", columns[1]: "positive" if columns[1] == "label" else f"y{i}", "split": "test" if i < 30 else "train"} for i in range(530)]
        return "\n".join(json.dumps(r) for r in rows).encode()

    def test_a_new_quote_names_the_fact_check_and_an_old_one_keeps_the_old_rule(self):
        _, new = self.job("product-descriptions")
        _, old = self.job("product-descriptions", strip_version=True)
        self.assertEqual(new["eval_version_hash"], document_hash(eval_version_document("product-descriptions", 2)))
        self.assertEqual(old["eval_version_hash"], document_hash(eval_version_document("product-descriptions", 1)))
        self.assertNotEqual(new["eval_version_hash"], old["eval_version_hash"])

    def test_the_old_hash_is_exactly_what_this_service_made_before(self):
        from ekido_core.recipes import recipe

        r = recipe("product-descriptions")
        before = document_hash({"recipe_id": r.recipe_id, "metric": r.metric, "floor": r.floor, "pass_score": r.pass_score,
                                "labels": list(r.labels), "instruction": r.instruction})
        _, old = self.job("product-descriptions", strip_version=True)
        self.assertEqual(old["eval_version_hash"], before)
        for recipe_id in ("ticket-sorter-hinglish", "review-sentiment"):
            r = recipe(recipe_id)
            expected = document_hash({"recipe_id": r.recipe_id, "metric": r.metric, "floor": r.floor, "pass_score": r.pass_score,
                                      "labels": list(r.labels), "instruction": r.instruction})
            self.assertEqual(self.job(recipe_id)[1]["eval_version_hash"], expected, recipe_id)


if __name__ == "__main__":
    unittest.main()
