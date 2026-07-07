import tempfile
from pathlib import Path
import unittest

from submission_policy import enforce_submission_policy, find_persisting_l2_controls


class SubmissionPolicyTest(unittest.TestCase):
    def _source_tree(self) -> Path:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for name in (
            "craftax_ext.cu",
            "craftax.cu",
            "craftax.cuh",
            "bench.py",
            "setup.py",
        ):
            (root / name).write_text("", encoding="utf-8")
        return root

    def test_accepts_active_sources_without_persistent_l2_controls(self):
        root = self._source_tree()
        enforce_submission_policy(root)
        self.assertEqual(find_persisting_l2_controls(root), {})

    def test_rejects_cuda_access_policy_window(self):
        root = self._source_tree()
        (root / "craftax_ext.cu").write_text(
            "auto attr = cudaStreamAttributeAccessPolicyWindow;\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            RuntimeError, "Persistent-L2 controls are forbidden"
        ):
            enforce_submission_policy(root)

    def test_rejects_python_runtime_lookup(self):
        root = self._source_tree()
        (root / "bench.py").write_text(
            'getattr(cudart, "cudaLimitPersistingL2CacheSize")\n',
            encoding="utf-8",
        )
        self.assertIn("bench.py", find_persisting_l2_controls(root))

    def test_ignores_cuda_comments_and_literals(self):
        root = self._source_tree()
        (root / "craftax_ext.cu").write_text(
            "// cudaStreamAttributeAccessPolicyWindow is prohibited\n"
            'const char* policy = "cudaAccessPropertyPersisting";\n',
            encoding="utf-8",
        )
        self.assertEqual(find_persisting_l2_controls(root), {})


if __name__ == "__main__":
    unittest.main()
