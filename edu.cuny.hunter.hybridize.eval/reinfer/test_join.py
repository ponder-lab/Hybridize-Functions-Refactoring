import csv
import os
import tempfile
import unittest

import join
import spec

PRIMARY = [
    "subject",
    "function",
    "module",
    "relative path",
    "beginning line",
    "definition ordinal",
]


def write(directory, name, columns, rows):
    with open(os.path.join(directory, name), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(PRIMARY + columns if columns[0] != "subject" else columns)
        writer.writerows(rows)


# Where each synthetic function begins; the join finds a row by its location in the analyzed tree.
LINES = {"scored": 1, "called": 4, "lonely": 8, "mapped": 20, "serving_fn": 30}


def key(function, path="m.py", ordinal=1):
    return ["s", function, "m", path, LINES.get(function, 99), ordinal]


class AxisVerdictTest(unittest.TestCase):
    def verdict(self, *classes):
        rows = [
            {
                "param index": "0",
                "container position": "",
                "type ordinal": str(n),
                "rank": "1",
                "dim index": "0",
                "dim class": c,
            }
            for n, c in enumerate(classes)
        ]
        axes, _ = join.axis_evidence(rows)
        return join.axis_verdict(axes[("", 0)])

    def test_one_extent_is_unnecessary(self):
        self.assertEqual(self.verdict("Constant,4", "Constant,4"), "unnecessary")

    def test_two_extents_are_required(self):
        self.assertEqual(self.verdict("Constant,4", "Constant,8"), "required")

    def test_dynamic_is_required(self):
        self.assertEqual(self.verdict("Constant,4", "Dynamic"), "required")

    def test_unresolved_is_undetermined(self):
        self.assertEqual(self.verdict("Constant,4", "Unresolved"), "undetermined")

    def test_varying_extents_win_over_an_unresolved_member(self):
        self.assertEqual(
            self.verdict("Constant,4", "Constant,8", "Unresolved"), "required"
        )

    def test_an_unknown_rank_is_kept(self):
        rows = [
            {
                "param index": "0",
                "container position": "",
                "type ordinal": "0",
                "rank": "TOP",
                "dim index": "",
                "dim class": "TOP",
            },
            {
                "param index": "0",
                "container position": "",
                "type ordinal": "1",
                "rank": "2",
                "dim index": "0",
                "dim class": "Constant,4",
            },
        ]
        axes, ranks = join.axis_evidence(rows)
        self.assertEqual(ranks, {"TOP", "2"})
        self.assertEqual(join.axis_verdict(axes[("", 0)]), "unnecessary")

    def test_an_unnamed_class_is_undetermined(self):
        self.assertEqual(self.verdict("Symbolic"), "undetermined")


class InferredTreeTest(unittest.TestCase):
    def test_leaf(self):
        self.assertEqual(
            join.inferred_tree({"dtype": "float32", "shape": "(None, 128)"}),
            spec.leaf("float32", [None, 128]),
        )
        self.assertEqual(
            join.inferred_tree({"dtype": "int32", "shape": "()"}),
            spec.leaf("int32", []),
        )
        self.assertEqual(
            join.inferred_tree({"dtype": "int32", "shape": "(20,)"}),
            spec.leaf("int32", [20]),
        )
        self.assertEqual(
            join.inferred_tree({"dtype": "int32", "shape": "None"}),
            spec.leaf("int32", None),
        )

    def test_sequence(self):
        tree = join.inferred_tree({"dtype": "float32", "shape": "[(2, 2), (3,)]"})
        self.assertEqual(
            tree["elements"], [spec.leaf("float32", [2, 2]), spec.leaf("float32", [3])]
        )
        self.assertFalse(tree["dtype_ambiguous"])

    def test_a_mixed_dtype_sequence_does_not_guess_positions(self):
        tree = join.inferred_tree({"dtype": "float32|int32", "shape": "[(2,), (3,)]"})
        self.assertTrue(tree["dtype_ambiguous"])
        self.assertEqual([e["dtype"] for e in tree["elements"]], [None, None])


class AmbiguousDtypeTest(unittest.TestCase):
    """A mixed-dtype inferred sequence has no element dtypes to compare; reading None as UNKNOWN would
    make every supplied dtype look TIGHTER."""

    INFERRED = join.inferred_tree({"dtype": "float32|int32", "shape": "[(2,), (3,)]"})

    def test_matching_shapes_are_undetermined_not_tighter(self):
        removed = spec.sequence([spec.leaf("float32", [2]), spec.leaf("int32", [3])])
        self.assertEqual(
            join.relate_entry(removed, self.INFERRED, "both"), join.UNDETERMINED
        )
        self.assertEqual(
            join.relate_entry(removed, self.INFERRED, "dtype"), join.UNDETERMINED
        )
        self.assertEqual(
            join.relate_entry(removed, self.INFERRED, "shape"), spec.AGREEMENT
        )
        self.assertEqual(
            join.relate_signature([removed], [self.INFERRED], "both"), join.UNDETERMINED
        )

    def test_incomparable_shapes_stay_incomparable(self):
        removed = spec.sequence([spec.leaf("float32", [5]), spec.leaf("int32", [3])])
        self.assertEqual(
            join.relate_entry(removed, self.INFERRED, "both"), spec.INCOMPARABLE
        )

    def test_determined_parameters_that_conflict_are_incomparable(self):
        removed = [
            spec.leaf("float32", [2]),
            spec.leaf("float32", [None]),
            spec.sequence([spec.leaf("float32", [2]), spec.leaf("int32", [3])]),
        ]
        inferred = [
            spec.leaf("float32", [None]),
            spec.leaf("float32", [2]),
            self.INFERRED,
        ]
        self.assertEqual(
            join.relate_signature(removed, inferred, "both"), spec.INCOMPARABLE
        )

    def test_an_unambiguous_signature_relates_as_the_order_does(self):
        removed, inferred = [spec.leaf("float32", [2, 3])], [
            spec.leaf("float32", [None, 3])
        ]
        self.assertEqual(
            join.relate_signature(removed, inferred, "both"), spec.SUPPLIED_TIGHTER
        )


class LibraryTest(unittest.TestCase):
    def test_paths(self):
        self.assertTrue(join.is_library("tf_image/core/bboxes/resize.py"))
        self.assertFalse(join.is_library("tests/test_resize.py"))
        self.assertFalse(
            join.is_library("integrations/tensorflow/e2e/matrix_ops_test.py")
        )
        self.assertFalse(
            join.is_library("examples/library/custom_transformer_training.py")
        )


class JoinSubjectTest(unittest.TestCase):
    """One subject, one function per outcome, against a synthetic evaluator output."""

    SUBJECT = {"repo": "r", "sha": "s", "kind": "signature", "roots": ["."]}

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.run = os.path.join(self.directory.name, "run")
        self.checkout = os.path.join(self.directory.name, "checkout")
        os.makedirs(self.run)
        os.makedirs(self.checkout)
        with open(os.path.join(self.checkout, "m.py"), "w") as f:
            f.write(
                "def scored(x):\n    pass\n\ndef called(x):\n    pass\n\ncalled(1)\n\ndef lonely(x):\n    pass\n"
            )
        functions = ["scored", "mapped", "called", "lonely", "serving_fn"]
        write(
            self.run,
            "functions.csv",
            ["method reference"],
            [key(f) + [""] for f in functions],
        )
        write(
            self.run,
            "parameters.csv",
            ["param index", "param name", "tensor types"],
            [key(f) + ["0", "x", ""] for f in functions],
        )
        write(
            self.run,
            "tensor_specs.csv",
            ["param index", "source", "dtype", "shape"],
            [key("scored") + ["0", "inferred", "float32", "(None, 3)"]],
        )
        write(
            self.run,
            "signature_absences.csv",
            ["param index", "source", "absence reason"],
            [
                key("called") + ["0", "absent", "UNKNOWN_DTYPE"],
                key("lonely") + ["", "absent", "NOT_ATTEMPTED"],
            ],
        )
        write(
            self.run,
            "parameter_dimensions.csv",
            [
                "param index",
                "param name",
                "is container",
                "container position",
                "type ordinal",
                "rank",
                "dim index",
                "dim class",
                "dtype",
                "dtype top",
            ],
            [
                key("scored")
                + [
                    "0",
                    "x",
                    "false",
                    "",
                    "0",
                    "2",
                    "0",
                    "Constant,2",
                    "FLOAT32",
                    "false",
                ],
                key("scored")
                + [
                    "0",
                    "x",
                    "false",
                    "",
                    "1",
                    "2",
                    "0",
                    "Constant,5",
                    "FLOAT32",
                    "false",
                ],
                key("scored")
                + [
                    "0",
                    "x",
                    "false",
                    "",
                    "0",
                    "2",
                    "1",
                    "Constant,3",
                    "FLOAT32",
                    "false",
                ],
                key("scored")
                + [
                    "0",
                    "x",
                    "false",
                    "",
                    "1",
                    "2",
                    "1",
                    "Constant,3",
                    "FLOAT32",
                    "false",
                ],
            ],
        )
        write(self.run, "calls.csv", ["subject", "callee", "expr"], [])
        write(
            self.run,
            "failed_preconditions.csv",
            ["refactoring", "severity", "code", "message"],
            [key("lonely") + ["", "3", "10", "m"]],
        )

    def tearDown(self):
        self.directory.cleanup()

    def record(self, qualname, removed, line):
        return {
            "file": "m.py",
            "qualname": qualname,
            "definition_ordinal": 1,
            "def_line": line,
            "stripped_first_line": line,
            "stripped_def_line": line,
            "signature_form": "keyword",
            "removed_source": removed,
            "decorator_callee": "tf.function",
            "other_arguments": [],
            "relaxation": {},
        }

    def test_outcomes(self):
        records = [
            self.record("scored", "[tf.TensorSpec([2, 3], tf.float32)]", 1),
            self.record("mapped", "[{'a': tf.TensorSpec([2])}]", 20),
            self.record("called", "[tf.TensorSpec([2])]", 4),
            self.record("lonely", "[tf.TensorSpec([2])]", 8),
            self.record("absent", "[tf.TensorSpec([2])]", 0),
            self.record("dynamic", "dataset.element_spec", 0),
        ]
        records[4]["qualname"] = "never_considered"
        functions, parameters, axes = join.join_subject(
            self.SUBJECT, records, self.run, self.checkout, trim={"sparse": True}
        )
        outcome = {r["function"]: r for r in functions}

        self.assertEqual(outcome["scored"]["outcome"], "scored")
        self.assertEqual(outcome["scored"]["relation"], spec.SUPPLIED_TIGHTER)
        self.assertEqual(outcome["scored"]["dtype relation"], spec.AGREEMENT)
        self.assertEqual(outcome["scored"]["shape relation"], spec.SUPPLIED_TIGHTER)
        # `mapped` has no evidence, no resolved call and no text caller: reachability takes precedence.
        self.assertEqual(outcome["mapped"]["outcome"], "no-call-site:trimmed")
        self.assertEqual(outcome["mapped"]["also applies"], "not-reproduced:mapping")
        self.assertEqual(outcome["called"]["outcome"], "not-reproduced:UNKNOWN_DTYPE")
        self.assertEqual(outcome["called"]["text callers"], 1)
        # A trimmed checkout whose caller search is not known to be complete says so.
        self.assertEqual(outcome["lonely"]["outcome"], "no-call-site:trimmed")
        self.assertEqual(
            outcome["lonely"]["failed preconditions"], "UNDETERMINABLE_TENSOR_PARAMETER"
        )
        self.assertEqual(
            outcome["never_considered"]["outcome"],
            "excluded:not-considered-by-the-tool",
        )
        self.assertTrue(
            outcome["dynamic"]["outcome"].startswith("excluded:unevaluable")
        )

        by_dim = {(a["function"], a["dim index"]): a for a in axes}
        self.assertEqual(by_dim[("scored", 0)]["verdict"], "required")
        self.assertEqual(by_dim[("scored", 0)]["extents"], "2|5")
        self.assertEqual(by_dim[("scored", 0)]["removed dim"], "2")
        self.assertEqual(by_dim[("scored", 1)]["verdict"], "unnecessary")
        self.assertEqual(
            [p["param name"] for p in parameters if p["function"] == "scored"], ["x"]
        )

    def test_the_evaluator_name_is_found_by_location(self):
        # The evaluator does not qualify a function nested in a block within a function (#992).
        functions, _, _ = join.join_subject(
            self.SUBJECT,
            [self.record("main.serving_fn", "[tf.TensorSpec([2])]", 30)],
            self.run,
            self.checkout,
        )
        self.assertEqual(functions[0]["evaluator function"], "serving_fn")
        self.assertNotEqual(
            functions[0]["outcome"], "excluded:not-considered-by-the-tool"
        )

    def test_a_different_function_at_the_line_is_not_taken(self):
        functions, _, _ = join.join_subject(
            self.SUBJECT,
            [self.record("other", "[tf.TensorSpec([2])]", 30)],
            self.run,
            self.checkout,
        )
        self.assertEqual(functions[0]["outcome"], "excluded:not-considered-by-the-tool")

    def test_a_failed_evaluation_keeps_its_functions(self):
        records = [
            self.record("scored", "[tf.TensorSpec([2, 3], tf.float32)]", 1),
            self.record("dynamic", "dataset.element_spec", 0),
        ]
        functions, _, _ = join.join_subject(
            self.SUBJECT, records, self.run, self.checkout, failure="OutOfMemoryError"
        )
        outcome = {r["function"]: r["outcome"] for r in functions}
        self.assertEqual(outcome["scored"], "evaluation-failed:OutOfMemoryError")
        # A spec that cannot be known is excluded whatever the evaluation did.
        self.assertTrue(outcome["dynamic"].startswith("excluded:unevaluable"))

    def test_a_called_mapping_is_a_form_miss(self):
        # With a caller, the tool had evidence and the dict form is what it cannot express.
        with open(os.path.join(self.checkout, "m.py"), "a") as f:
            f.write("mapped_call = mapped(1)\n")
        functions, _, _ = join.join_subject(
            self.SUBJECT,
            [self.record("mapped", "[{'a': tf.TensorSpec([2])}]", 20)],
            self.run,
            self.checkout,
        )
        self.assertEqual(functions[0]["outcome"], "not-reproduced:mapping")
        self.assertEqual(functions[0]["also applies"], "")

    def test_relaxation_outcomes(self):
        relax = {"repo": "r", "sha": "s", "kind": "relax_shapes", "roots": ["."]}
        records = [
            self.record("scored", "", 1),  # has dimension rows
            self.record("called", "", 4),  # a text caller, no dimension rows
            self.record("lonely", "", 8),  # nothing reaches it
        ]
        for r in records:
            r["signature_form"] = "none"
            r["removed_source"] = None
        functions, _, _ = join.join_subject(relax, records, self.run, self.checkout)
        outcome = {r["function"]: r["outcome"] for r in functions}
        self.assertEqual(outcome["scored"], "relax-shapes")
        self.assertEqual(outcome["called"], "not-reached:call-graph")
        self.assertEqual(outcome["lonely"], "no-call-site:in-tree")

    def test_complete_scope_is_in_tree(self):
        records = [self.record("lonely", "[tf.TensorSpec([2])]", 8)]
        functions, _, _ = join.join_subject(
            self.SUBJECT,
            records,
            self.run,
            self.checkout,
            trim={"sparse": True, "caller_scope_complete": True},
        )
        self.assertEqual(functions[0]["outcome"], "no-call-site:in-tree")

    def test_ground_truth_replaces_a_non_literal(self):
        records = [self.record("scored", "dataset.element_spec", 1)]
        truth = {
            "scored": {
                "structure": {"_list": [{"dtype": "float32", "shape": [None, 3]}]}
            },
            "obtained_by": "ran it",
        }
        functions, _, _ = join.join_subject(
            self.SUBJECT, records, self.run, self.checkout, ground_truth=truth
        )
        self.assertEqual(functions[0]["outcome"], "scored")
        self.assertEqual(functions[0]["relation"], spec.AGREEMENT)
        self.assertEqual(functions[0]["obtained by"], "evaluated: ran it")

    def test_a_sequence_axis_reads_its_element_of_the_removed_spec(self):
        write(
            self.run,
            "parameter_dimensions.csv",
            [
                "param index",
                "param name",
                "is container",
                "container position",
                "type ordinal",
                "rank",
                "dim index",
                "dim class",
                "dtype",
                "dtype top",
            ],
            [
                key("scored")
                + [
                    "0",
                    "x",
                    "true",
                    "1",
                    "0",
                    "2",
                    "0",
                    "Constant,5",
                    "FLOAT32",
                    "false",
                ]
            ],
        )
        records = [
            self.record("scored", "[[tf.TensorSpec([2]), tf.TensorSpec([5, 7])]]", 1)
        ]
        _, _, axes = join.join_subject(self.SUBJECT, records, self.run, self.checkout)
        self.assertEqual(
            [(a["container position"], a["dim index"], a["removed dim"]) for a in axes],
            [("1", 0, "5")],
        )

    def test_ground_truth_is_not_given_to_same_named_twins(self):
        records = [
            self.record("scored", "dataset.element_spec", 1),
            {
                **self.record("scored", "dataset.element_spec", 1),
                "definition_ordinal": 2,
            },
        ]
        truth = {
            "scored": {
                "structure": {"_list": [{"dtype": "float32", "shape": [None, 3]}]}
            }
        }
        functions, _, _ = join.join_subject(
            self.SUBJECT, records, self.run, self.checkout, ground_truth=truth
        )
        for row in functions:
            self.assertTrue(
                row["outcome"].startswith("excluded:unevaluable"), row["outcome"]
            )
            self.assertIn("share that name", row["outcome"])


class ModuleNameTest(unittest.TestCase):
    def test_a_file_at_the_root(self):
        self.assertEqual(join.module_name("A.py", ["."]), "A")

    def test_a_nested_module_is_dotted_by_package_path(self):
        self.assertEqual(
            join.module_name("tensorflow_tts/models/mb_melgan.py", ["."]),
            "tensorflow_tts.models.mb_melgan",
        )

    def test_a_package_init_is_the_package(self):
        self.assertEqual(join.module_name("pkg/sub/__init__.py", ["."]), "pkg.sub")

    def test_the_deepest_of_nested_roots_names_it(self):
        self.assertEqual(join.module_name("src/pkg/m.py", [".", "src"]), "pkg.m")
        self.assertEqual(join.module_name("src/pkg/m.py", ["src", "."]), "pkg.m")

    def test_a_file_under_no_root_has_no_module(self):
        self.assertIsNone(join.module_name("examples/m.py", ["src"]))

    def test_a_component_pydev_rejects_names_nothing(self):
        self.assertIsNone(join.module_name("my-scripts/m.py", ["."]))


class ResolvedCallsTest(unittest.TestCase):
    """``calls.csv`` names a call target by its module and its bare name."""

    def rows(self, *callees):
        return [{"subject": "s", "callee": c, "expr": "e"} for c in callees]

    def test_a_method_is_matched_by_its_module_and_bare_name(self):
        rows = self.rows("A.inference", "A.inference", "B.inference", "A.other")
        self.assertEqual(
            join.resolved_calls(rows, "TFMBMelGANGenerator.inference", "A"), 2
        )

    def test_a_method_in_a_nested_module(self):
        rows = self.rows(
            "tensorflow_tts.models.mb_melgan.inference", "tensorflow_tts.inference"
        )
        self.assertEqual(
            join.resolved_calls(
                rows,
                "TFMBMelGANGenerator.inference",
                join.module_name("tensorflow_tts/models/mb_melgan.py", ["."]),
            ),
            1,
        )

    def test_a_method_with_no_module_matches_nothing(self):
        self.assertEqual(
            join.resolved_calls(self.rows("A.inference"), "C.inference"), 0
        )

    def test_a_plain_function_is_matched_as_before(self):
        rows = self.rows("train", "a.b.train", "a.b.retrain", "other.train_step")
        self.assertEqual(join.resolved_calls(rows, "train"), 2)
        self.assertEqual(join.resolved_calls(rows, "train", "a.b"), 2)


class ResolvedCallsJoinTest(unittest.TestCase):
    """The join matches a method's calls and marks a bare name its module defines more than once."""

    SOURCE = (
        "class Generator:\n"  # 1
        "    def inference(self, x):\n"  # 2
        "        pass\n"  # 3
        "\n"  # 4
        "class A:\n"  # 5
        "    def update(self, x):\n"  # 6
        "        pass\n"  # 7
        "\n"  # 8
        "class B:\n"  # 9
        "    def update(self, x):\n"  # 10
        "        pass\n"  # 11
        "\n"  # 12
        "def plain(x):\n"  # 13
        "    pass\n"  # 14
    )
    PATH = "tensorflow_tts/models/mb_melgan.py"
    SUBJECT = {"repo": "r", "sha": "s", "kind": "signature", "roots": ["."]}

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.run = os.path.join(self.directory.name, "run")
        self.checkout = os.path.join(self.directory.name, "checkout")
        os.makedirs(self.run)
        os.makedirs(os.path.join(self.checkout, os.path.dirname(self.PATH)))
        with open(os.path.join(self.checkout, self.PATH), "w") as f:
            f.write(self.SOURCE)
        located = {"inference": 2, "update": 6, "plain": 13}
        write(
            self.run,
            "functions.csv",
            ["method reference"],
            [
                ["s", name, "mb_melgan", self.PATH, line, 1, ""]
                for name, line in located.items()
            ]
            + [["s", "update", "mb_melgan", self.PATH, 10, 2, ""]],
        )
        module = "tensorflow_tts.models.mb_melgan"
        write(
            self.run,
            "calls.csv",
            ["subject", "callee", "expr"],
            [
                ["s", module + ".inference", "self.inference(x)"],
                ["s", module + ".update", "self.update(x)"],
                ["s", "other.inference", "o.inference(x)"],
            ],
        )

    def tearDown(self):
        self.directory.cleanup()

    def record(self, qualname, line, ordinal=1):
        return {
            "file": self.PATH,
            "qualname": qualname,
            "definition_ordinal": ordinal,
            "def_line": line,
            "stripped_first_line": line,
            "stripped_def_line": line,
            "signature_form": "keyword",
            "removed_source": "[tf.TensorSpec([2])]",
            "decorator_callee": "tf.function",
            "other_arguments": [],
            "relaxation": {},
        }

    def test_method_calls_are_counted_and_shared_names_marked(self):
        functions, _, _ = join.join_subject(
            self.SUBJECT,
            [
                self.record("Generator.inference", 2),
                self.record("A.update", 6),
                self.record("B.update", 10),
                self.record("plain", 13),
            ],
            self.run,
            self.checkout,
        )
        row = {r["function"]: r for r in functions}
        # No text caller exists, so only the resolved call keeps the method from no-call-site.
        self.assertEqual(row["Generator.inference"]["text callers"], 0)
        self.assertEqual(row["Generator.inference"]["resolved calls"], 1)
        self.assertFalse(row["Generator.inference"]["resolved calls shared"])
        self.assertEqual(
            row["Generator.inference"]["outcome"], "not-reproduced:unknown"
        )
        # Two classes define `update`: each counts the one call, which may be its namesake's.
        for name in ("A.update", "B.update"):
            self.assertEqual(row[name]["resolved calls"], 1)
            self.assertTrue(row[name]["resolved calls shared"])
        self.assertEqual(row["plain"]["resolved calls"], 0)
        self.assertFalse(row["plain"]["resolved calls shared"])
        self.assertEqual(row["plain"]["outcome"], "no-call-site:in-tree")

    def test_a_subject_without_roots_reads_from_the_checkout_root(self):
        subject = {k: v for k, v in self.SUBJECT.items() if k != "roots"}
        functions, _, _ = join.join_subject(
            subject, [self.record("Generator.inference", 2)], self.run, self.checkout
        )
        self.assertEqual(functions[0]["resolved calls"], 1)

    def test_an_unparsable_file_leaves_the_shared_column_empty(self):
        # The join's interpreter cannot read Python 2, yet the evaluator still reported the function.
        with open(os.path.join(self.checkout, self.PATH), "a") as f:
            f.write("print 'python 2'\n")
        functions, _, _ = join.join_subject(
            self.SUBJECT,
            [self.record("Generator.inference", 2)],
            self.run,
            self.checkout,
        )
        self.assertEqual(functions[0]["resolved calls"], 1)
        self.assertEqual(functions[0]["resolved calls shared"], "")


class ModuleSuffixesTest(unittest.TestCase):
    def test_each_suffix_on_a_package_boundary_is_counted_per_module(self):
        suffixes = join.module_suffixes(["a.b.resize", "a.c.resize", "resize"])
        self.assertEqual(suffixes["resize"], 3)
        self.assertEqual(suffixes["b.resize"], 1)
        self.assertEqual(suffixes["a.b.resize"], 1)
        self.assertNotIn("esize", suffixes)


class ShortModuleNameTest(unittest.TestCase):
    """PyDev may spell a callee's module by a dot-suffix of it, which counts only when it is unique."""

    FILES = {
        "models/core/tf_models/abstract_model.py": "AbstractModel.train_step",
        "tf_image/core/bboxes/resize.py": "Resizer.resize",
        "tf_image/core/masks/resize.py": "Resizer.resize",
    }
    SUBJECT = {"repo": "r", "sha": "s", "kind": "signature", "roots": ["."]}

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.run = os.path.join(self.directory.name, "run")
        self.checkout = os.path.join(self.directory.name, "checkout")
        os.makedirs(self.run)
        for path, qualname in self.FILES.items():
            os.makedirs(os.path.join(self.checkout, os.path.dirname(path)))
            klass, name = qualname.split(".")
            with open(os.path.join(self.checkout, path), "w") as f:
                f.write(f"class {klass}:\n    def {name}(self, x):\n        pass\n")

    def tearDown(self):
        self.directory.cleanup()

    def join(self, *callees):
        """Each function's ``(resolved calls, ambiguous short names)``, keyed by its file."""
        write(
            self.run,
            "calls.csv",
            ["subject", "callee", "expr"],
            [["s", c, "e"] for c in callees],
        )
        records = [
            {
                "file": path,
                "qualname": qualname,
                "definition_ordinal": 1,
                "def_line": 2,
                "stripped_first_line": 2,
                "stripped_def_line": 2,
                "signature_form": "keyword",
                "removed_source": "[tf.TensorSpec([2])]",
                "decorator_callee": "tf.function",
                "other_arguments": [],
                "relaxation": {},
            }
            for path, qualname in self.FILES.items()
        ]
        functions, _, _ = join.join_subject(
            self.SUBJECT, records, self.run, self.checkout
        )
        return {
            r["relative path"]: (r["resolved calls"], r["ambiguous short names"])
            for r in functions
        }

    def test_a_unique_basename_counts_both_forms(self):
        model = "models/core/tf_models/abstract_model.py"
        self.assertEqual(
            self.join("models.core.tf_models.abstract_model.train_step")[model], (1, 0)
        )
        self.assertEqual(
            self.join(
                "models.core.tf_models.abstract_model.train_step",
                "abstract_model.train_step",
            )[model],
            (2, 0),
        )

    def test_a_file_with_no_function_still_shares_a_basename(self):
        # Every analyzed file counts, not only those holding a decorated function.
        os.makedirs(os.path.join(self.checkout, "legacy"))
        with open(os.path.join(self.checkout, "legacy", "abstract_model.py"), "w"):
            pass
        counts = self.join("abstract_model.train_step")
        self.assertEqual(counts["models/core/tf_models/abstract_model.py"], (0, 1))

    def test_a_shared_basename_matches_neither_and_is_ambiguous(self):
        counts = self.join("resize.resize")
        self.assertEqual(counts["tf_image/core/bboxes/resize.py"], (0, 1))
        self.assertEqual(counts["tf_image/core/masks/resize.py"], (0, 1))

    def test_a_unique_intermediate_suffix_counts(self):
        counts = self.join(
            "bboxes.resize.resize", "tf_models.abstract_model.train_step"
        )
        self.assertEqual(counts["tf_image/core/bboxes/resize.py"], (1, 0))
        self.assertEqual(counts["tf_image/core/masks/resize.py"], (0, 0))
        self.assertEqual(counts["models/core/tf_models/abstract_model.py"], (1, 0))

    def test_the_root_relative_form_counts_though_its_basename_is_shared(self):
        counts = self.join("tf_image.core.bboxes.resize.resize")
        self.assertEqual(counts["tf_image/core/bboxes/resize.py"], (1, 0))
        self.assertEqual(counts["tf_image/core/masks/resize.py"], (0, 0))

    def test_a_suffix_off_a_package_boundary_never_matches(self):
        counts = self.join("odel.train_step", "_model.train_step", "esize.resize")
        for path in self.FILES:
            self.assertEqual(counts[path], (0, 0))


class GroundTruthIdentityTest(unittest.TestCase):
    def record(self, file, ordinal):
        return {"file": file, "qualname": "f", "definition_ordinal": ordinal}

    def test_an_unqualified_entry_is_not_given_to_twins(self):
        records = [self.record("a.py", 1), self.record("b.py", 1)]
        truth = {"f": {"structure": {}}}
        for record in records:
            entry, reason = join.ground_truth_for(truth, record, records)
            self.assertIsNone(entry)
            self.assertIn("which of the 2 stripped functions", reason)

    def test_a_qualified_entry_goes_to_its_twin_only(self):
        records = [self.record("a.py", 1), self.record("b.py", 1)]
        truth = {"f": {"structure": {}, "file": "b.py", "definition_ordinal": 1}}
        self.assertEqual(
            join.ground_truth_for(truth, records[0], records), (None, None)
        )
        self.assertIs(join.ground_truth_for(truth, records[1], records)[0], truth["f"])

    def test_a_file_alone_tells_twins_in_different_files_apart(self):
        records = [self.record("a.py", 1), self.record("b.py", 1)]
        truth = {"f": {"structure": {}, "file": "b.py"}}
        self.assertEqual(
            join.ground_truth_for(truth, records[0], records), (None, None)
        )
        self.assertIs(join.ground_truth_for(truth, records[1], records)[0], truth["f"])

    def test_a_file_alone_does_not_tell_twins_in_one_file_apart(self):
        records = [self.record("a.py", 1), self.record("a.py", 2)]
        truth = {"f": {"structure": {}, "file": "a.py"}}
        self.assertIsNone(join.ground_truth_for(truth, records[0], records)[0])

    def test_an_ordinal_alone_does_not_tell_twins_in_different_files_apart(self):
        records = [self.record("a.py", 1), self.record("b.py", 1)]
        truth = {"f": {"structure": {}, "definition_ordinal": 1}}
        for record in records:
            self.assertIsNone(join.ground_truth_for(truth, record, records)[0])

    def test_an_ordinal_alone_tells_twins_in_one_file_apart(self):
        records = [self.record("a.py", 1), self.record("a.py", 2)]
        truth = {"f": {"structure": {}, "definition_ordinal": 2}}
        self.assertEqual(
            join.ground_truth_for(truth, records[0], records), (None, None)
        )
        self.assertIs(join.ground_truth_for(truth, records[1], records)[0], truth["f"])

    def test_a_unique_name_needs_no_qualification(self):
        records = [self.record("a.py", 1)]
        truth = {"f": {"structure": {}}}
        self.assertIs(join.ground_truth_for(truth, records[0], records)[0], truth["f"])


class RemovedLeafTest(unittest.TestCase):
    def test_a_container_position_selects_the_sequence_element(self):
        (tree,) = spec.parse_signature("[[tf.TensorSpec([2]), tf.TensorSpec([5, 7])]]")
        self.assertEqual(join.removed_leaf(tree, "1")["shape"], [5, 7])
        self.assertIsNone(join.removed_leaf(tree, ""))
        self.assertIsNone(join.removed_leaf(tree, "2"))

    def test_a_direct_parameter_is_its_own_leaf(self):
        (tree,) = spec.parse_signature("[tf.TensorSpec([3])]")
        self.assertIs(join.removed_leaf(tree, ""), tree)
        self.assertIsNone(join.removed_leaf(tree, "0"))


class PreconditionNamesTest(unittest.TestCase):
    def test_read_from_the_enum(self):
        names = join.precondition_names()
        self.assertEqual(names[10], "UNDETERMINABLE_TENSOR_PARAMETER")
        self.assertEqual(names[3], "UNDETERMINABLE_SIDE_EFFECTS")


if __name__ == "__main__":
    unittest.main()
