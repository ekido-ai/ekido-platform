"""Few examples is offered per task: what is not offered is refused before anyone pays."""
import unittest

from tests.test_distill import Base, held_out, seeds

TASK = "ticket-sorter-hinglish"


class Offer(Base):
    def quote(self, n_seeds=30, distill=True):
        c = self.client("asha@example.com")
        made = c.post(f"/v1/orgs/{self.org}/datasets", json={"recipe_id": TASK, "train": seeds(n_seeds), "test": held_out()})
        self.assertEqual(made.status_code, 201, made.text)
        return c.post(f"/v1/orgs/{self.org}/quotes", json={"dataset_id": made.json()["dataset_id"], "distill": distill})

    def offered(self):
        return {r["recipe_id"] for r in self.client("asha@example.com").get("/v1/recipes").json() if r["few_examples"]}


class SwitchedOn(Offer):
    def test_only_the_named_tasks_are_offered(self):
        recipes = {r["recipe_id"]: r for r in self.client("asha@example.com").get("/v1/recipes").json()}
        self.assertEqual({rid for rid, r in recipes.items() if r["few_examples"]}, {TASK, "review-sentiment"})
        for rid in (TASK, "review-sentiment"):
            self.assertEqual(recipes[rid]["few_examples_limits"], {"min_train_rows": 30, "max_train_rows": 100, "min_test_rows": 20})
            self.assertEqual(self.client("asha@example.com").get(f"/v1/recipes/{rid}").json()["few_examples_limits"],
                             {"min_train_rows": 30, "max_train_rows": 100, "min_test_rows": 20})
        invoice = self.client("asha@example.com").get("/v1/recipes/invoice-fields").json()
        self.assertIs(invoice["few_examples"], False)
        self.assertNotIn("few_examples_limits", invoice)
        self.assertEqual(set(invoice), {"recipe_id", "title", "task", "columns", "labels", "metric", "floor", "quality_terms", "few_examples", "base_models"})

    def test_an_offered_task_gets_one_price_for_both_steps(self):
        r = self.quote()
        self.assertEqual((r.status_code, r.json()["distill"]), (201, True))

    def test_fewer_seeds_than_the_product_promises_are_refused_before_payment(self):
        for n in (1, 29):
            with self.subTest(n_seeds=n):
                r = self.quote(n_seeds=n)
                self.assertEqual((r.status_code, r.json()["error"]), (422, "TOO_FEW_SEEDS"))
        self.assertEqual(self.quote(n_seeds=30).status_code, 201)
        self.assertEqual(self.quote(n_seeds=1, distill=False).status_code, 201)  # an ordinary job is not touched

    def test_more_seeds_than_the_teacher_takes_are_refused_before_payment(self):
        r = self.quote(n_seeds=101)
        self.assertEqual((r.status_code, r.json()["error"]), (422, "TOO_MANY_SEEDS"))
        self.assertEqual(self.quote(n_seeds=100).status_code, 201)


class SwitchedOff(Offer):
    OFFERED = ""

    def test_it_is_off_unless_an_operator_names_a_task(self):
        self.assertEqual(self.offered(), set())
        for recipe in self.client("asha@example.com").get("/v1/recipes").json():
            self.assertIs(recipe["few_examples"], False)
            self.assertNotIn("few_examples_limits", recipe)
        r = self.quote()
        self.assertEqual((r.status_code, r.json()["error"]), (409, "FEW_EXAMPLES_UNAVAILABLE"))
        self.assertEqual(self.quote(distill=False).status_code, 201)  # an ordinary job is not touched


if __name__ == "__main__":
    unittest.main()
