"""The 1.5B model is offered per task, and quotes accept the API contract's short model names and recipe id."""
import unittest

from tests.test_distill import Base, held_out, seeds

TASK = "ticket-sorter-hinglish"
SMALL, LARGE = "qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct"


class Choice(Base):
    def dataset(self, recipe=TASK):
        made = self.client("asha@example.com").post(f"/v1/orgs/{self.org}/datasets", json={"recipe_id": recipe, "train": seeds(40), "test": held_out()})
        self.assertEqual(made.status_code, 201, made.text)
        return made.json()["dataset_id"]

    def quote(self, body):
        return self.client("asha@example.com").post(f"/v1/orgs/{self.org}/quotes", json=body)

    def models(self):
        return {r["recipe_id"]: r["base_models"] for r in self.client("asha@example.com").get("/v1/recipes").json()}


class Off(Choice):
    def test_only_the_small_model_is_offered(self):
        self.assertTrue(all(m == [SMALL] for m in self.models().values()))

    def test_the_contract_shape_works_for_the_small_model(self):
        r = self.quote({"dataset_id": self.dataset(), "recipe_id": TASK, "base_model": SMALL})
        self.assertEqual(r.status_code, 201, r.text)
        self.assertEqual(r.json()["base_model"], "Qwen/Qwen2.5-0.5B-Instruct")

    def test_the_old_shape_still_works(self):
        self.assertEqual(self.quote({"dataset_id": self.dataset()}).status_code, 201)

    def test_the_large_model_is_refused_before_payment(self):
        for name in (LARGE, "Qwen/Qwen2.5-1.5B-Instruct"):
            with self.subTest(name=name):
                r = self.quote({"dataset_id": self.dataset(), "base_model": name})
                self.assertEqual((r.status_code, r.json()["error"]), (409, "MODEL_UNAVAILABLE"))

    def test_a_recipe_id_must_match_the_dataset(self):
        r = self.quote({"dataset_id": self.dataset(), "recipe_id": "review-sentiment", "base_model": SMALL})
        self.assertEqual((r.status_code, r.json()["error"]), (422, "RECIPE_MISMATCH"))

    def test_an_unknown_model_is_refused(self):
        r = self.quote({"dataset_id": self.dataset(), "base_model": "llama-3-70b"})
        self.assertEqual(r.status_code, 422)


class On(Choice):
    LARGE = TASK

    def test_the_named_task_offers_both(self):
        models = self.models()
        self.assertEqual(models[TASK], [SMALL, LARGE])
        self.assertEqual(models["review-sentiment"], [SMALL])

    def test_the_large_model_is_quoted_with_its_full_id(self):
        r = self.quote({"dataset_id": self.dataset(), "recipe_id": TASK, "base_model": LARGE})
        self.assertEqual(r.status_code, 201, r.text)
        self.assertEqual(r.json()["base_model"], "Qwen/Qwen2.5-1.5B-Instruct")


if __name__ == "__main__":
    unittest.main()
