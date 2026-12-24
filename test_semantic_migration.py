import unittest
from pathlib import Path


SQL_PATH = Path(__file__).parent / "database" / "semantic_retrieval_prepared.sql"


def _parentheses_are_balanced(sql: str) -> bool:
    depth = 0
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False
    index = 0

    while index < len(sql):
        char = sql[index]
        nxt = sql[index + 1] if index + 1 < len(sql) else ""

        if in_line_comment:
            if char == "\n":
                in_line_comment = False
            index += 1
            continue

        if in_block_comment:
            if char == "*" and nxt == "/":
                in_block_comment = False
                index += 2
            else:
                index += 1
            continue

        if in_single:
            if char == "'" and nxt == "'":
                index += 2
                continue
            if char == "'":
                in_single = False
            index += 1
            continue

        if in_double:
            if char == '"' and nxt == '"':
                index += 2
                continue
            if char == '"':
                in_double = False
            index += 1
            continue

        if char == "-" and nxt == "-":
            in_line_comment = True
            index += 2
            continue
        if char == "/" and nxt == "*":
            in_block_comment = True
            index += 2
            continue
        if char == "'":
            in_single = True
        elif char == '"':
            in_double = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False

        index += 1

    return (
        depth == 0
        and not in_single
        and not in_double
        and not in_block_comment
    )


class PreparedSemanticMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sql = SQL_PATH.read_text(encoding="utf-8")

    def test_sql_file_exists_and_has_three_complete_functions(self):
        self.assertEqual(self.sql.count("CREATE OR REPLACE FUNCTION"), 3)
        self.assertEqual(self.sql.count("AS $function$"), 3)
        self.assertEqual(self.sql.count("$function$;"), 3)
        self.assertEqual(self.sql.count("DO $permissions$"), 1)
        self.assertEqual(self.sql.count("$permissions$;"), 1)

    def test_sql_delimiters_and_parentheses_are_balanced(self):
        self.assertTrue(_parentheses_are_balanced(self.sql))
        self.assertEqual(self.sql.count("'^[0-9a-f]{64}$'"), 1)

    def test_batch_writer_rejects_invalid_or_partial_batches(self):
        self.assertIn("Invalid embedding batch payload", self.sql)
        self.assertIn("duplicate record IDs", self.sql)
        self.assertIn("Embedding update count mismatch", self.sql)
        self.assertIn("jsonb_array_length(item.value->'embedding') <> 768", self.sql)


    def test_bot_answer_model_is_locked_to_flash_lite(self):
        import ast

        bot_path = Path(__file__).parent / "bot.py"
        tree = ast.parse(bot_path.read_text(encoding="utf-8"))
        values = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in {
                        "GEMINI_MODEL",
                        "GEMINI_FALLBACK_MODEL",
                    }:
                        values[target.id] = node.value

        primary = values.get("GEMINI_MODEL")
        fallback = values.get("GEMINI_FALLBACK_MODEL")
        self.assertIsInstance(primary, ast.Constant)
        self.assertEqual(primary.value, "gemini-3.5-flash-lite")
        self.assertIsInstance(fallback, ast.Name)
        self.assertEqual(fallback.id, "GEMINI_MODEL")


    def test_live_evaluation_runner_is_also_locked_to_flash_lite(self):
        runner = Path(__file__).parent / "scripts" / "gemini_live_eval.py"
        source = runner.read_text(encoding="utf-8")
        self.assertIn('model = "gemini-3.5-flash-lite"', source)
        self.assertIn("fallback = model", source)
        self.assertNotIn('os.environ.get("GEMINI_MODEL"', source)

    def test_answer_and_source_tables_are_not_deleted_or_rewritten(self):
        self.assertNotRegex(self.sql, r"(?im)^\s*(DROP|TRUNCATE|DELETE)\s")
        self.assertIn("UPDATE public.questions AS target", self.sql)
        self.assertIn("UPDATE public.passages AS target", self.sql)
        self.assertIn("UPDATE public.rules AS target", self.sql)


if __name__ == "__main__":
    unittest.main(verbosity=2)
