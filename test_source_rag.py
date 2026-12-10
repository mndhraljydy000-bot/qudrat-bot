import unittest
from types import SimpleNamespace
from source_rag import build_source_context, clear_source_image_cache, load_source_images, search_source_questions

class FakeRpc:
    def __init__(self, rows):
        self.rows, self.args = rows, None
    def rpc(self, name, args):
        self.args = (name, args)
        return self
    def execute(self):
        return SimpleNamespace(data=self.rows)

class FakeStorageBucket:
    def __init__(self, parent):
        self.parent = parent
    def download(self, path):
        self.parent.paths.append(path)
        if path in self.parent.fail_paths:
            raise RuntimeError("network failure")
        return b"PNGDATA:" + path.encode()

class FakeStorage:
    def __init__(self):
        self.paths, self.fail_paths = [], set()
    def from_(self, bucket):
        assert bucket == "qudrat-source-pages"
        return FakeStorageBucket(self)

class FakeSupabase(FakeRpc):
    def __init__(self, rows):
        super().__init__(rows)
        self.storage = FakeStorage()

def q(path="muaser/muaser_p013.png", needs_image=True, **extra):
    base = {
        "source_code": "muaser", "needs_image": needs_image, "image_storage_path": path,
        "scan_page": 13, "printed_page_label": None, "page_audit_status": "pending",
        "question_text": "سؤال تجريبي", "options": ["أ", "ب"], "stored_answer": "أ",
        "explanation": "شرح تجريبي", "verified": False,
    }
    base.update(extra)
    return base

class SourceRagTests(unittest.TestCase):
    def setUp(self):
        clear_source_image_cache()
    def test_search_calls_source_aware_rpc(self):
        client = FakeSupabase([q()])
        rows = search_source_questions(client, "نص السؤال", 3)
        self.assertEqual(len(rows), 1)
        self.assertEqual(client.args[0], "search_qudrat_questions_for_source")
        self.assertEqual(client.args[1]["query_text"], "نص السؤال")
        self.assertEqual(client.args[1]["source_code_filter"], "muaser")
    def test_search_clamps_requested_limit(self):
        client = FakeSupabase([])
        search_source_questions(client, "سؤال", 99)
        self.assertEqual(client.args[1]["match_count"], 5)
    def test_images_download_only_when_needed_and_limit_context(self):
        rows = [q(), q(), q(needs_image=False), q(path="muaser/muaser_p014.png")]
        client = FakeSupabase(rows)
        images = load_source_images(client, rows, max_images=2)
        self.assertEqual(len(images), 1)
        self.assertEqual(client.storage.paths, ["muaser/muaser_p013.png"])
        self.assertEqual(images[0]["mime_type"], "image/png")
    def test_non_muaser_paths_are_not_downloaded(self):
        rows = [q(path="einstein/einstein_p010.png", source_code="einstein")]
        client = FakeSupabase(rows)
        self.assertEqual(load_source_images(client, rows), [])
        self.assertEqual(client.storage.paths, [])
    def test_context_marks_unverified_answer(self):
        context = build_source_context([q()])
        self.assertIn("غير موثقة", context)
        self.assertIn("المعاصر", context)
        self.assertIn("صفحة المسح رقم 13", context)
    def test_download_errors_are_non_fatal(self):
        row = q()
        client = FakeSupabase([row])
        client.storage.fail_paths.add(row["image_storage_path"])
        self.assertEqual(load_source_images(client, [row]), [])
    def test_missing_query_returns_no_results(self):
        client = FakeSupabase([q()])
        self.assertEqual(search_source_questions(client, "   "), [])
        self.assertIsNone(client.args)

if __name__ == "__main__":
    unittest.main(verbosity=2)
