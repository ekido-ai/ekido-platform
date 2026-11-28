"""A paid job says it is paid in rupees, and still starts on a Coordinator that cannot take the field."""

import unittest

from ekido_platform.v1_jobs import create_paid_job

BODY = {"workload": {"w": 1}, "policy": {"p": 1}, "budget_usdc": "5.000000", "deadline_seconds": 60}


class Coordinator:
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def __call__(self, method, path, body):
        self.sent.append((method, path, body))
        return self.answers.pop(0)


class CreatePaidJob(unittest.TestCase):
    def test_the_job_is_created_as_a_rupee_job(self):
        coordinator = Coordinator((200, {"job_id": "job-1"}))
        self.assertEqual(create_paid_job(coordinator, BODY), (200, {"job_id": "job-1"}))
        self.assertEqual(coordinator.sent, [("POST", "/jobs", {**BODY, "payment_rail": "fiat"})])
        self.assertNotIn("payment_rail", BODY)  # the caller's body is not changed

    def test_a_coordinator_that_does_not_know_the_field_gets_the_job_without_it(self):
        refused = {"detail": [{"type": "extra_forbidden", "loc": ["body", "payment_rail"], "msg": "Extra inputs are not permitted", "input": "fiat"}]}
        coordinator = Coordinator((422, refused), (200, {"job_id": "job-1"}))
        self.assertEqual(create_paid_job(coordinator, BODY), (200, {"job_id": "job-1"}))
        self.assertEqual([sent[2] for sent in coordinator.sent], [{**BODY, "payment_rail": "fiat"}, BODY])

    def test_a_coordinator_without_the_rupee_rail_gets_the_job_without_it(self):
        refused = {"detail": "payment_rail fiat needs the Platform rail on this server (platform_url and platform_internal_token)"}
        coordinator = Coordinator((422, refused), (200, {"job_id": "job-1"}))
        self.assertEqual(create_paid_job(coordinator, BODY)[0], 200)
        self.assertEqual(coordinator.sent[1][2], BODY)

    def test_any_other_refusal_is_not_retried(self):
        for answer in ((422, {"detail": "bad spec"}), (401, {"detail": "payment_rail"}), (500, None)):
            with self.subTest(answer=answer):
                coordinator = Coordinator(answer)
                self.assertEqual(create_paid_job(coordinator, BODY), answer)
                self.assertEqual(len(coordinator.sent), 1)


if __name__ == "__main__":
    unittest.main()
