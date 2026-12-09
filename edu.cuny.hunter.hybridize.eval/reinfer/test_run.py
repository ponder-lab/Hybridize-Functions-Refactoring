import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest

import run


class WriteCsvTest(unittest.TestCase):
    def test_no_rows_still_writes_the_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "reinfer_axes.csv")
            run.write_csv(path, [], run.join.COLUMNS["axes"])
            with open(path) as f:
                self.assertEqual(f.read().strip(), ",".join(run.join.COLUMNS["axes"]))


class FailureOfTest(unittest.TestCase):
    def test_the_exit_code_is_the_witness(self):
        self.assertIsNone(run.failure_of("", 0))

    def test_a_completion_line_does_not_override_the_exit_code(self):
        self.assertEqual(
            run.failure_of(
                "!MESSAGE Evaluation completed: all 1 project(s) succeeded.\n", 1
            ),
            "did-not-complete (launcher exit 1)",
        )

    def test_out_of_memory(self):
        self.assertEqual(
            run.failure_of("java.lang.OutOfMemoryError: Java heap space\n", 13),
            "OutOfMemoryError",
        )

    def test_stack_overflow(self):
        self.assertEqual(
            run.failure_of(
                "!MESSAGE Application error\njava.lang.StackOverflowError\n", 13
            ),
            "StackOverflowError",
        )

    def test_a_skipped_project_names_its_exception(self):
        log = (
            "!MESSAGE Evaluation completed: 0 of 1 project(s) succeeded, 1 failed and were skipped: "
            "p (CoreException: Project p has a script, a.py, that none of its PYTHONPATH entries cover)\n"
        )
        self.assertEqual(run.failure_of(log, 6), "CoreException")

    def test_a_skip_whose_reason_was_not_logged(self):
        self.assertEqual(run.failure_of("", 6), "skipped (reason not logged)")

    def test_an_unexplained_stop(self):
        self.assertEqual(
            run.failure_of("nothing useful\n", 9), "did-not-complete (launcher exit 9)"
        )


class ProjectNameTest(unittest.TestCase):
    def test_a_committed_project_file_names_the_project(self):
        with tempfile.TemporaryDirectory() as d:
            work = os.path.join(d, "gpt-2-tensorflow2.0-88dfc145b")
            os.makedirs(work)
            with open(os.path.join(work, ".project"), "w") as f:
                f.write(
                    "<projectDescription>\n\t<name>gpt-2-tensorflow2.0</name>\n</projectDescription>\n"
                )
            self.assertEqual(run.project_name(work), "gpt-2-tensorflow2.0")

    def test_without_one_the_directory_names_it(self):
        with tempfile.TemporaryDirectory() as d:
            work = os.path.join(d, "tf-image-15977b3c6")
            os.makedirs(work)
            self.assertEqual(run.project_name(work), "tf-image-15977b3c6")


class CopySparseTest(unittest.TestCase):
    """The selection is git's own non-cone sparse checkout, directory matches included."""

    FILES = [
        "a/x.py",
        "a/y.txt",
        "a/b/x.py",
        "a/b/c/x.py",
        "a/d.py/inner.txt",
        "ab.py",
        "x.py",
        "b/x.py",
    ]

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.source = os.path.join(self.directory.name, "source")
        for path in self.FILES:
            os.makedirs(
                os.path.dirname(os.path.join(self.source, path)) or self.source,
                exist_ok=True,
            )
            with open(os.path.join(self.source, path), "w") as f:
                # Distinct content, so that no two paths share a blob.
                f.write(f"# {path}\n")
        with open(os.path.join(self.source, ".gitattributes"), "w") as f:
            f.write("a/x.py export-ignore\n")
        git = ["git", "-C", self.source, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", self.source], check=True)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "c"], check=True)

    def tearDown(self):
        self.directory.cleanup()

    def copy(self, patterns):
        work = os.path.join(self.directory.name, "work")
        shutil.rmtree(work, ignore_errors=True)
        run.copy_sparse(self.source, self.source, work, patterns)
        return sorted(
            os.path.relpath(os.path.join(d, f), work)
            for d, _, fs in os.walk(work)
            for f in fs
            if f != ".gitattributes"
        )

    def test_selections_follow_git(self):
        # Each expectation is what `git sparse-checkout set --no-cone` materializes: a pattern that
        # matches a directory takes everything under it, and an export rule changes nothing.
        cases = {
            ("/a/**",): [
                "a/b/c/x.py",
                "a/b/x.py",
                "a/d.py/inner.txt",
                "a/x.py",
                "a/y.txt",
            ],
            ("/a/*.py",): ["a/d.py/inner.txt", "a/x.py"],
            ("/a/b",): ["a/b/c/x.py", "a/b/x.py"],
            ("/x.py", "/a/b"): ["a/b/c/x.py", "a/b/x.py", "x.py"],
            ("/a/**/*.py",): ["a/b/c/x.py", "a/b/x.py", "a/d.py/inner.txt", "a/x.py"],
        }
        for patterns, expected in cases.items():
            with self.subTest(patterns=patterns):
                self.assertEqual(self.copy(list(patterns)), expected)

    def test_a_blob_a_partial_clone_lacks_is_refused(self):
        # A blobless clone sparse to x.py never fetched a/b/x.py's blob; selecting it must fail the
        # copy, not leave the file out.
        subprocess.run(
            ["git", "-C", self.source, "config", "uploadpack.allowFilter", "true"],
            check=True,
        )
        partial = os.path.join(self.directory.name, "partial")
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--filter=blob:none",
                "--sparse",
                "file://" + self.source,
                partial,
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", partial, "sparse-checkout", "set", "--no-cone", "/x.py"],
            check=True,
        )
        work = os.path.join(self.directory.name, "work")
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            run.copy_sparse(partial, partial, work, ["/x.py", "/a/b/x.py"])
        self.assertEqual(
            sorted(os.listdir(partial)),
            [".git", "x.py"],
            "the partial clone was not written to",
        )

    def test_a_selection_of_nothing_is_refused(self):
        with self.assertRaises(RuntimeError):
            self.copy(["/missing.py"])

    def test_a_subdirectory_of_a_repository_is_refused(self):
        with self.assertRaises(RuntimeError):
            run.copy_sparse(
                self.source,
                os.path.join(self.source, "a"),
                os.path.join(self.directory.name, "w"),
                ["/x.py"],
            )


class TrimTest(unittest.TestCase):
    SUBJECT = {
        "path": "p",
        "notes": "the subject's own notes",
        "sparse": ["/a.py"],
        "caller_scope_complete": True,
        "trim_note": "why",
    }

    def test_the_trim_is_read_from_the_manifest_entry(self):
        self.assertEqual(
            run.trim_of(self.SUBJECT, {}),
            {"sparse": ["/a.py"], "caller_scope_complete": True, "note": "why"},
        )

    def test_a_local_source_is_added(self):
        self.assertEqual(run.trim_of(self.SUBJECT, {"source": "/s"})["source"], "/s")

    def test_a_malformed_trim_is_refused(self):
        for field, value in (
            ("sparse", True),
            ("sparse", "/a.py"),
            ("sparse", []),
            ("exclude", "tensorflow1"),
            ("caller_scope_complete", "yes"),
            ("trim_note", 1),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(RuntimeError):
                    run.trim_of({**self.SUBJECT, field: value}, {})

    def test_a_trim_field_in_the_local_config_is_refused(self):
        for local in (
            {"sparse": ["/b.py"]},
            {"exclude": ["x"]},
            {"note": "n"},
            {"truncate": {"a.py": 1}},
        ):
            with self.subTest(local=local):
                with self.assertRaisesRegex(RuntimeError, "belongs in the manifest"):
                    run.trim_of(self.SUBJECT, local)

    def test_a_truncate_is_read_as_declared(self):
        truncate = {"models/core/a.py": 107, "b.py": 1}
        self.assertEqual(
            run.trim_of({**self.SUBJECT, "truncate": truncate}, {})["truncate"],
            truncate,
        )

    def test_a_malformed_truncate_is_refused(self):
        for value in (
            {},
            [],
            ["a.py", 1],
            "a.py",
            107,
            {"": 1},
            {"a.py": 0},
            {"a.py": -1},
            {"a.py": True},
            {"a.py": 1.0},
            {"a.py": "107"},
            {"a.py": None},
            {"/abs/a.py": 1},
            {"../a.py": 1},
            {"core/../../a.py": 1},
            {"core/..": 1},
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "^p: truncate"):
                    run.trim_of({**self.SUBJECT, "truncate": value}, {})


class TruncateTest(unittest.TestCase):
    """A ``truncate`` cuts files of the analyzed copy, never of the checkout, to a prefix of their
    lines. Its paths are relative to the copy's root, as the per-function ``file`` keys are, here
    with the repository nested one directory below the checkout's root."""

    # Lines 1-6 parse; line 9 does not.
    MODEL = (
        b"import tensorflow as tf\n\n\n"
        b"@tf.function(input_signature=[tf.TensorSpec([3])])\n"
        b"def f(x):\n    return x\n\n\ndef broken(:\n    pass\n"
    )
    # CRLF; lines 1-3 parse, line 4 does not.
    DEBUG = (
        b"from core.tf_models import abstract_model\r\n\r\n"
        b"abstract_model.f(tf.ones([3]))\r\nprint(  # never closed\r\n"
    )
    MODEL_PATH = "models/core/tf_models/abstract_model.py"
    DEBUG_PATH = "models/core/tf_models/exploratory/debug_experiments.py"

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.source = os.path.join(self.directory.name, "models-eaed30742")
        repository = os.path.join(self.source, "models")
        for path, data in (
            (self.MODEL_PATH, self.MODEL),
            (self.DEBUG_PATH, self.DEBUG),
        ):
            os.makedirs(os.path.dirname(os.path.join(self.source, path)), exist_ok=True)
            with open(os.path.join(self.source, path), "wb") as f:
                f.write(data)
        git = ["git", "-C", repository, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", repository], check=True)
        subprocess.run(git + ["config", "core.autocrlf", "false"], check=True)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "c"], check=True)
        head = subprocess.run(
            git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        self.subject = {
            "path": "models-eaed30742",
            "sha": head.stdout.strip(),
            "functions": [],
        }
        self.work = os.path.join(self.directory.name, "out", "models-eaed30742")

    def tearDown(self):
        self.directory.cleanup()

    def read(self, root, path):
        with open(os.path.join(root, path), "rb") as f:
            return f.read()

    def assert_checkout_untouched(self):
        self.assertEqual(self.read(self.source, self.MODEL_PATH), self.MODEL)
        self.assertEqual(self.read(self.source, self.DEBUG_PATH), self.DEBUG)
        status = subprocess.run(
            ["git", "-C", os.path.join(self.source, "models"), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(status.stdout, "")

    def copy(self, truncate):
        return run.analyzed_copy(
            self.subject, self.source, self.work, {"truncate": truncate}
        )

    def test_the_copy_keeps_the_prefix_byte_for_byte_and_records_it(self):
        trim, _ = self.copy({self.DEBUG_PATH: 3})
        kept = b"from core.tf_models import abstract_model\r\n\r\nabstract_model.f(tf.ones([3]))\r\n"
        self.assertEqual(self.read(self.work, self.DEBUG_PATH), kept)
        self.assertEqual(trim["truncate"], {self.DEBUG_PATH: 3})
        self.assertEqual(
            trim["truncate_applied"],
            {
                self.DEBUG_PATH: {
                    "lines kept": 3,
                    "original lines": 4,
                    "original sha256": hashlib.sha256(self.DEBUG).hexdigest(),
                    "kept sha256": hashlib.sha256(kept).hexdigest(),
                }
            },
        )
        self.assert_checkout_untouched()

    def test_the_copy_is_truncated_before_it_is_stripped(self):
        # The model's tail does not parse, so stripping it before the cut would fail.
        self.subject["functions"] = [
            {"file": self.MODEL_PATH, "qualname": "f", "line": 5}
        ]
        trim, records = self.copy({self.MODEL_PATH: 6, self.DEBUG_PATH: 3})
        self.assertEqual(
            [(r["file"], r["qualname"]) for r in records], [(self.MODEL_PATH, "f")]
        )
        self.assertEqual(
            self.read(self.work, self.MODEL_PATH),
            b"import tensorflow as tf\n\n\n@tf.function()\ndef f(x):\n    return x\n",
        )
        self.assertEqual(
            trim["truncate_applied"][self.MODEL_PATH]["original lines"], 10
        )
        self.assert_checkout_untouched()

    def test_lines_keep_their_own_endings(self):
        for data, lines in (
            (b"", []),
            (b"a\n", [b"a\n"]),
            (b"a\r\nb", [b"a\r\n", b"b"]),
            (b"a\rb\n\n", [b"a\rb\n", b"\n"]),
        ):
            with self.subTest(data=data):
                self.assertEqual(run.lines_of(data), lines)
                self.assertEqual(b"".join(run.lines_of(data)), data)

    def assert_refused(self, truncate, reason):
        with self.assertRaisesRegex(RuntimeError, reason) as refusal:
            self.copy(truncate)
        (path,) = truncate
        self.assertIn("models-eaed30742: ", str(refusal.exception))
        self.assertIn(path, str(refusal.exception))
        self.assert_checkout_untouched()

    def test_a_missing_file_is_refused(self):
        self.assert_refused(
            {"core/tf_models/exploratory/debug_experiments.py": 3}, "no such file"
        )

    def test_a_file_shorter_than_the_cut_is_refused(self):
        self.assert_refused({self.DEBUG_PATH: 5}, "has only 4 lines")

    def test_a_prefix_that_does_not_parse_is_refused(self):
        self.assert_refused({self.DEBUG_PATH: 4}, "do not parse")

    def test_a_directory_is_refused(self):
        self.assert_refused({"models/core": 1}, "not a regular file")

    def test_a_file_under_a_symbolic_link_is_refused(self):
        # Writing through the link would reach the checkout.
        os.makedirs(os.path.dirname(self.work))
        run.prepare(self.subject, self.source, self.work)
        os.remove(os.path.join(self.work, self.DEBUG_PATH))
        os.symlink(
            os.path.join(self.source, self.DEBUG_PATH),
            os.path.join(self.work, self.DEBUG_PATH),
        )
        with self.assertRaisesRegex(RuntimeError, "symbolic link"):
            run.truncate_copy(self.subject, self.work, {self.DEBUG_PATH: 3})
        self.assert_checkout_untouched()


class PrepareTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.source = os.path.join(self.directory.name, "source")
        for path in ("keep/a.py", "tensorflow1/b.py", "top.py"):
            os.makedirs(os.path.dirname(os.path.join(self.source, path)), exist_ok=True)
            with open(os.path.join(self.source, path), "w") as f:
                f.write("x = 1\n")
        git = ["git", "-C", self.source, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", self.source], check=True)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "c"], check=True)
        head = subprocess.run(
            git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        self.subject = {"sha": head.stdout.strip()}

    def tearDown(self):
        self.directory.cleanup()

    def test_an_excluded_tree_is_left_out(self):
        work = os.path.join(self.directory.name, "work")
        run.prepare(self.subject, self.source, work, exclude=["tensorflow1"])
        self.assertTrue(os.path.exists(os.path.join(work, "keep", "a.py")))
        self.assertTrue(os.path.exists(os.path.join(work, "top.py")))
        self.assertFalse(os.path.exists(os.path.join(work, "tensorflow1")))
        self.assertFalse(os.path.exists(os.path.join(work, ".git")))

    def test_an_ignored_file_is_refused(self):
        with open(os.path.join(self.source, ".gitignore"), "w") as f:
            f.write("build/\n")
        git = ["git", "-C", self.source, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["add", ".gitignore"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "ignore"], check=True)
        head = subprocess.run(
            git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        os.makedirs(os.path.join(self.source, "build"))
        with open(os.path.join(self.source, "build", "gen.py"), "w") as f:
            f.write("y = 2\n")
        with self.assertRaises(RuntimeError):
            run.prepare(
                {"sha": head.stdout.strip()},
                self.source,
                os.path.join(self.directory.name, "w"),
            )

    def files(self, work):
        return sorted(
            os.path.relpath(os.path.join(d, f), work)
            for d, _, fs in os.walk(work)
            for f in fs
        )

    def test_a_sparse_trim_copies_only_the_matching_files_of_the_commit(self):
        # A file missing from the working tree is still copied: the trim reads the commit, not the
        # checkout, so how the local checkout happens to be sparse does not matter.
        os.remove(os.path.join(self.source, "keep", "a.py"))
        subprocess.run(
            ["git", "-C", self.source, "update-index", "--skip-worktree", "keep/a.py"],
            check=True,
        )
        work = os.path.join(self.directory.name, "work")
        run.prepare(self.subject, self.source, work, sparse=["/keep/*.py"])
        self.assertEqual(self.files(work), ["keep/a.py"])

    def test_sparse_and_exclude_together_are_refused(self):
        with self.assertRaises(RuntimeError):
            run.prepare(
                {**self.subject, "path": "p"},
                self.source,
                os.path.join(self.directory.name, "w"),
                exclude=["tensorflow1"],
                sparse=["/top.py"],
            )

    def test_a_sparse_trim_matching_nothing_is_refused(self):
        with self.assertRaises(RuntimeError):
            run.prepare(
                self.subject,
                self.source,
                os.path.join(self.directory.name, "w"),
                sparse=["/missing.py"],
            )

    def test_a_different_head_is_refused(self):
        with self.assertRaises(RuntimeError):
            run.prepare(
                {"sha": "0" * 40}, self.source, os.path.join(self.directory.name, "w")
            )


if __name__ == "__main__":
    unittest.main()
