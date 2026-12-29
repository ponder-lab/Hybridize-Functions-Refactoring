package edu.cuny.hunter.hybridize.core.analysis;

import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.isPythonScalarKey;
import static edu.cuny.hunter.hybridize.core.analysis.Information.INPUT_SIGNATURE_INFERENCE;
import static edu.cuny.hunter.hybridize.core.analysis.Information.SET_ARGUMENT;
import static edu.cuny.hunter.hybridize.core.analysis.Information.SPECULATIVE_ANALYSIS;
import static edu.cuny.hunter.hybridize.core.analysis.Information.UNRESOLVED_DECORATOR;
import static edu.cuny.hunter.hybridize.core.analysis.PreconditionFailure.HAS_PRIMITIVE_PARAMETERS;
import static edu.cuny.hunter.hybridize.core.analysis.PreconditionFailure.HAS_PYTHON_SIDE_EFFECTS;
import static edu.cuny.hunter.hybridize.core.analysis.PreconditionSuccess.P1;
import static edu.cuny.hunter.hybridize.core.analysis.PreconditionSuccess.P2;
import static edu.cuny.hunter.hybridize.core.analysis.PreconditionSuccess.P3;
import static edu.cuny.hunter.hybridize.core.analysis.PreconditionSuccess.P4;
import static edu.cuny.hunter.hybridize.core.analysis.PreconditionSuccess.P5;
import static edu.cuny.hunter.hybridize.core.analysis.PreconditionSuccess.P6;
import static edu.cuny.hunter.hybridize.core.analysis.Refactoring.CONVERT_EAGER_FUNCTION_TO_HYBRID;
import static edu.cuny.hunter.hybridize.core.analysis.Refactoring.OPTIMIZE_HYBRID_FUNCTION;
import static edu.cuny.hunter.hybridize.core.analysis.Transformation.CONVERT_TO_EAGER;
import static edu.cuny.hunter.hybridize.core.analysis.Transformation.CONVERT_TO_HYBRID;
import static edu.cuny.hunter.hybridize.core.analysis.Transformation.RECONFIGURE;
import static edu.cuny.hunter.hybridize.core.analysis.Util.getAllParentNames;
import static edu.cuny.hunter.hybridize.core.utils.Util.getPythonPath;
import static edu.cuny.hunter.hybridize.core.wala.ml.PythonModRefWithBuiltinFunctions.PythonModVisitorWithBuiltinFunctions.GLOBAL_FILE_SYSTEM_POINTER_KEY;
import static edu.cuny.hunter.hybridize.core.wala.ml.PythonModRefWithBuiltinFunctions.PythonModVisitorWithBuiltinFunctions.GLOBAL_OUTPUT_STREAM_POINTER_KEY;
import static java.lang.Boolean.FALSE;
import static java.lang.Boolean.TRUE;
import static org.eclipse.core.runtime.Platform.getLog;
import static org.python.pydev.parser.visitors.NodeUtils.getFullRepresentationString;
import static org.python.pydev.parser.visitors.NodeUtils.getOffset;

import java.io.File;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.Deque;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.SortedSet;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Predicate;
import java.util.function.Supplier;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import org.eclipse.core.resources.IFile;
import org.eclipse.core.resources.IProject;
import org.eclipse.core.runtime.CoreException;
import org.eclipse.core.runtime.ILog;
import org.eclipse.core.runtime.IProgressMonitor;
import org.eclipse.core.runtime.SubMonitor;
import org.eclipse.jface.text.BadLocationException;
import org.eclipse.jface.text.IDocument;
import org.eclipse.jface.text.IRegion;
import org.eclipse.jface.text.Region;
import org.eclipse.ltk.core.refactoring.FileStatusContext;
import org.eclipse.ltk.core.refactoring.RefactoringStatus;
import org.eclipse.ltk.core.refactoring.RefactoringStatusContext;
import org.eclipse.ltk.core.refactoring.RefactoringStatusEntry;
import org.eclipse.text.edits.DeleteEdit;
import org.eclipse.text.edits.InsertEdit;
import org.eclipse.text.edits.MalformedTreeException;
import org.eclipse.text.edits.MultiTextEdit;
import org.eclipse.text.edits.ReplaceEdit;
import org.eclipse.text.edits.TextEdit;
import org.osgi.framework.FrameworkUtil;
import org.python.pydev.ast.codecompletion.shell.AbstractShell;
import org.python.pydev.ast.refactoring.AbstractPyRefactoring;
import org.python.pydev.ast.refactoring.HierarchyNodeModel;
import org.python.pydev.ast.refactoring.IPyRefactoring2;
import org.python.pydev.ast.refactoring.RefactoringRequest;
import org.python.pydev.core.IPythonNature;
import org.python.pydev.core.docutils.ImportHandle;
import org.python.pydev.core.docutils.ImportHandle.ImportHandleInfo;
import org.python.pydev.core.docutils.PyImportsHandling;
import org.python.pydev.core.docutils.PySelection;
import org.python.pydev.parser.jython.SimpleNode;
import org.python.pydev.parser.jython.ast.Assign;
import org.python.pydev.parser.jython.ast.Attribute;
import org.python.pydev.parser.jython.ast.Call;
import org.python.pydev.parser.jython.ast.ClassDef;
import org.python.pydev.parser.jython.ast.FunctionDef;
import org.python.pydev.parser.jython.ast.If;
import org.python.pydev.parser.jython.ast.Module;
import org.python.pydev.parser.jython.ast.Name;
import org.python.pydev.parser.jython.ast.NameTok;
import org.python.pydev.parser.jython.ast.Num;
import org.python.pydev.parser.jython.ast.Raise;
import org.python.pydev.parser.jython.ast.Return;
import org.python.pydev.parser.jython.ast.Tuple;
import org.python.pydev.parser.jython.ast.VisitorBase;
import org.python.pydev.parser.jython.ast.argumentsType;
import org.python.pydev.parser.jython.ast.decoratorsType;
import org.python.pydev.parser.jython.ast.exprType;
import org.python.pydev.parser.jython.ast.expr_contextType;
import org.python.pydev.parser.jython.ast.keywordType;
import org.python.pydev.parser.jython.ast.name_contextType;
import org.python.pydev.parser.jython.ast.stmtType;
import org.python.pydev.parser.jython.ast.suiteType;
import org.python.pydev.parser.visitors.NodeUtils;

import com.google.common.collect.Sets;
import com.google.common.collect.Sets.SetView;
import com.ibm.wala.cast.ipa.callgraph.AstGlobalPointerKey;
import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.ipa.callgraph.ScopeMappingInstanceKeys.ScopeMappingInstanceKey;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ipa.summaries.PythonInstanceMethodTrampoline;
import com.ibm.wala.cast.python.loader.IPythonClass;
import com.ibm.wala.cast.python.ml.analysis.AppliedDTypeCoercion;
import com.ibm.wala.cast.python.ml.analysis.AppliedDTypeCoercion.Resolution;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis;
import com.ibm.wala.cast.python.ml.client.CallTargets;
import com.ibm.wala.cast.python.ml.client.PythonScalarDTypes;
import com.ibm.wala.cast.python.ml.client.PythonScalarDTypes.Kind;
import com.ibm.wala.cast.python.ml.client.PythonScalarDTypes.ScalarDType;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.RaggedDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.StaticFieldKey;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.ipa.modref.DelegatingExtendedHeapModel;
import com.ibm.wala.ipa.modref.ExtendedHeapModel;
import com.ibm.wala.ipa.modref.ModRef;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAPhiInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.Iterator2Iterable;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import com.python.pydev.analysis.refactoring.refactorer.Refactorer;

import edu.cuny.hunter.hybridize.core.analysis.InferenceResult.AbsenceReason;
import edu.cuny.hunter.hybridize.core.utils.RefactoringAvailabilityTester;
import edu.cuny.hunter.hybridize.core.wala.ml.PythonModRefWithBuiltinFunctions;

/**
 * A representation of a (syntactic) Python function.
 *
 * @author <a href="mailto:rk1424@hunter.cuny.edu">Raffi Khatchadourian</a>
 * @author <a href="mailto:tcastrovelez@gradcenter.cuny.edu">Tatiana Castro Vélez</a>
 */
public class Function {

	/**
	 * The prefix Ariadne gives the name of a global's field.
	 */
	private static final String GLOBAL_PREFIX = "global ";

	/**
	 * The prefix Ariadne gives the name of a code body declared in a script.
	 */
	private static final String SCRIPT_PREFIX = "script ";

	/**
	 * The name the parser gives the global holding a {@code def}'s default, {@code <function>_default_<position>}.
	 */
	private static final Pattern PARSER_DEFAULT_BINDING = Pattern.compile(GLOBAL_PREFIX + "[A-Za-z_]\\w*_default_\\d+");

	/**
	 * Used for speculative analysis of the function name.
	 */
	private static final String FUNCTION_NAME_CONTEXT_REGEX = ".*(train|test).*_step|call|__call__|run_model|.*inference";

	/**
	 * Parameters that may be passed to a tf.fuction decorator. Parameter descriptions found at:
	 * https://tensorflow.org/versions/r2.9/api_docs/python/tf/function Note: We are also parsing the deprecated parameters specified in the
	 * documentation. Users can still use these deprecated parameters. Therefore we need to be able to account for them. Please refer to
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/wiki/tf.function-parameter's-version-information to see more
	 * information about the tf.function parameters according to the versions.
	 */
	public class HybridizationParameters {

		private static final String AUTOGRAPH = "autograph";

		private static final String EXPERIMENTAL_AUTOGRAPH_OPTIONS = "experimental_autograph_options";

		private static final String EXPERIMENTAL_COMPILE = "experimental_compile";

		private static final String EXPERIMENTAL_FOLLOW_TYPE_HINTS = "experimental_follow_type_hints";

		private static final String EXPERIMENTAL_IMPLEMENTS = "experimental_implements";

		private static final String EXPERIMENTAL_RELAX_SHAPES = "experimental_relax_shapes";

		private static final String FUNC = "func";

		private static final String INPUT_SIGNATURE = "input_signature";

		private static final String JIT_COMPILE = "jit_compile";

		private static final String REDUCE_RETRACING = "reduce_retracing";

		/**
		 * The positional parameter order of {@code tf.function} as of TensorFlow 2.9 (the version this tool's tests target). When a user
		 * writes {@code @tf.function(some_callable, [tf.TensorSpec(...)])} the second argument binds to {@code input_signature} by
		 * position, etc. This array lets us map a positional index back to the parameter name without consulting PyDev's symbol-resolution
		 * machinery (which is brittle across PyDev versions and TF stub variants). The TF API is stable across the [2.0, 2.11] range we
		 * support; if a future TF version shuffles parameters, this array (along with `Util.isHybrid`'s acceptance window) would need an
		 * update. Tracks #108.
		 */
		private static final String[] TF_FUNCTION_POSITIONAL_PARAMS = { FUNC, INPUT_SIGNATURE, AUTOGRAPH, JIT_COMPILE, REDUCE_RETRACING,
				EXPERIMENTAL_IMPLEMENTS, EXPERIMENTAL_AUTOGRAPH_OPTIONS, EXPERIMENTAL_RELAX_SHAPES, EXPERIMENTAL_COMPILE,
				EXPERIMENTAL_FOLLOW_TYPE_HINTS };

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter autograph.
		 */
		private boolean autoGraphParam;

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter experimental_follow_type_hints.
		 */
		private boolean experimentalFollowTypeHintsParam;

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter experimental_autograph_options.
		 */
		private boolean experimentalAutographOptionsParam;

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter experimental_implements.
		 */
		private boolean experimentalImplementsParam;

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter func.
		 */
		private boolean funcParam;

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter input_signature.
		 */
		private boolean inputSignatureParam;

		/**
		 * The {@link InputSignature} parsed from an {@code input_signature=[tf.TensorSpec(...)]} argument supplied to this
		 * {@link Function}'s {@code @tf.function} decorator (in either keyword or positional form), or {@link Optional#empty} when none was
		 * supplied or its content could not be fully modeled. See {@link #getSuppliedInputSignature()} for the presence/parse contract.
		 */
		private Optional<InputSignature> suppliedInputSignature = Optional.empty();

		/**
		 * The AST expression node of the supplied {@code input_signature} argument's value—the {@code [tf.TensorSpec(...)]} list/tuple, or
		 * the bare name referencing one (#834)—whether supplied by keyword or by position, or {@code null} when none was supplied. Always
		 * the node at the decorator site, never a resolved referent. Retained for reporting and for narrowing a broader literal signature
		 * (issue 808); a signature given by name is never edited. See {@link #getSuppliedInputSignatureNode()}.
		 */
		private exprType suppliedInputSignatureNode;

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter jit_compile.
		 */
		private boolean jitCompileParam;

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter reduce_retracing.
		 */
		private boolean reduceRetracingParam;

		private void computeParameters() {
			// Use the hybrid decorator cached by `computeHybridization` (#118). That method already iterated every
			// decorator on this function and stored the hybrid hit in `Function.this.hybridDecorator`; we no
			// longer need to re-run the per-decorator `isHybrid` probe here.
			decoratorsType tfFunctionDecorator = Function.this.hybridDecorator;

			if (tfFunctionDecorator == null)
				throw new IllegalStateException(
						"No hybrid decorator was cached on " + Function.this + ". computeHybridization must run before computeParameters.");
			// tfFunctionDecorator must be an instance of Call, because that's the only way we have parameters.
			if (tfFunctionDecorator.func instanceof Call) {
				Call callFunction = (Call) tfFunctionDecorator.func;

				// Process positional arguments (#108). `tf.function`'s parameter order is hardcoded above in
				// `TF_FUNCTION_POSITIONAL_PARAMS`; arg[i] binds to that array's i-th name. Excess positional args
				// past the array length are silently ignored (Python would raise `TypeError` at decoration time,
				// which we don't try to mirror; the precondition framework would later flag the function as
				// non-hybridizable for unrelated reasons).
				exprType[] positionalArgs = callFunction.args;
				if (positionalArgs != null) {
					int limit = Math.min(positionalArgs.length, TF_FUNCTION_POSITIONAL_PARAMS.length);
					for (int i = 0; i < limit; i++) {
						this.markParam(TF_FUNCTION_POSITIONAL_PARAMS[i]);

						// Parse the content of a positionally supplied `input_signature` (e.g. `@tf.function(None, [tf.TensorSpec(...)])`,
						// where index 1 binds to `input_signature`). Python forbids passing the same parameter both positionally and by
						// keyword, so this and the keyword branch below cannot both set the field for a well-formed decorator.
						if (INPUT_SIGNATURE.equals(TF_FUNCTION_POSITIONAL_PARAMS[i])) {
							this.suppliedInputSignatureNode = positionalArgs[i];
							this.suppliedInputSignature = this.modelSuppliedInputSignature(positionalArgs[i]);
						}
					}
				}

				// Process keyword arguments. Keyword args are unordered; each carries its parameter name
				// directly. A user can mix positional and keyword in the same call (e.g.
				// `@tf.function(my_func, autograph=False)`); both branches mark the same fields.
				keywordType[] keywords = callFunction.keywords;
				for (keywordType keyword : keywords)
					if (keyword.arg instanceof NameTok) {
						NameTok name = (NameTok) keyword.arg;
						this.markParam(name.id);

						// Parse the content of a keyword-form `input_signature=[tf.TensorSpec(...)]`.
						if (INPUT_SIGNATURE.equals(name.id)) {
							this.suppliedInputSignatureNode = keyword.value;
							this.suppliedInputSignature = this.modelSuppliedInputSignature(keyword.value);
						}
					}
			} // else, tf.function is used without parameters.
		}

		/**
		 * Set the appropriate {@code *Param} field for the given {@code tf.function} parameter name. Recognizes both current names and the
		 * deprecated aliases ({@code experimental_compile} → {@code jit_compile}, {@code experimental_relax_shapes} →
		 * {@code reduce_retracing}). Unknown names are logged at {@code WARNING} level but otherwise ignored; they may belong to a future
		 * TF version we don't model yet. Intermediate step toward the original ask in #204 (custom exception + test); the log surfaces the
		 * signal without sacrificing forward-compatibility.
		 *
		 * @param paramName The parameter name passed to {@code @tf.function(...)}, exactly as it appears in the call.
		 */
		private void markParam(String paramName) {
			switch (paramName) {
			case FUNC -> this.funcParam = true;
			case INPUT_SIGNATURE -> this.inputSignatureParam = true;
			case AUTOGRAPH -> this.autoGraphParam = true;
			case JIT_COMPILE, EXPERIMENTAL_COMPILE -> this.jitCompileParam = true;
			case REDUCE_RETRACING, EXPERIMENTAL_RELAX_SHAPES -> this.reduceRetracingParam = true;
			case EXPERIMENTAL_IMPLEMENTS -> this.experimentalImplementsParam = true;
			case EXPERIMENTAL_AUTOGRAPH_OPTIONS -> this.experimentalAutographOptionsParam = true;
			case EXPERIMENTAL_FOLLOW_TYPE_HINTS -> this.experimentalFollowTypeHintsParam = true;
			default -> LOG.warn("Unknown @tf.function argument: " + paramName + " on " + Function.this + ".");
			}
		}

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter autograph.
		 *
		 * @return True iff this {@link decoratorsType} has parameter autograph.
		 */
		public boolean hasAutoGraphParam() {
			return this.autoGraphParam;
		}

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter experimental_autograph_options.
		 *
		 * @return True iff this {@link decoratorsType} has parameter experimental_autograph_options.
		 */
		public boolean hasExperimentalAutographOptionsParam() {
			return this.experimentalAutographOptionsParam;
		}

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter experimental_follow_type_hints.
		 *
		 * @return True iff this {@link decoratorsType} has parameter experimental_follow_type_hints.
		 */
		public boolean hasExperimentalFollowTypeHintsParam() {
			return this.experimentalFollowTypeHintsParam;
		}

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter experimental_implements.
		 *
		 * @return True iff this {@link decoratorsType} has parameter experimental_implements.
		 */
		public boolean hasExperimentalImplementsParam() {
			return this.experimentalImplementsParam;
		}

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter func.
		 *
		 * @return True iff this {@link decoratorsType} has parameter func.
		 */
		public boolean hasFuncParam() {
			return this.funcParam;
		}

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter input_signature.
		 *
		 * @return True iff this {@link decoratorsType} has parameter input_signature.
		 */
		public boolean hasInputSignatureParam() {
			return this.inputSignatureParam;
		}

		/**
		 * The {@link InputSignature} parsed from an {@code input_signature=[tf.TensorSpec(...)]} argument supplied to this
		 * {@link Function}'s {@code @tf.function} decorator, in either keyword or positional form.
		 * <p>
		 * This getter and {@link #hasInputSignatureParam()} together carry a three-state contract that downstream reconfiguration must
		 * honor to avoid clobbering a user's signature:
		 * <ul>
		 * <li>{@code hasInputSignatureParam() == false}: no {@code input_signature} was supplied. Inference may synthesize one and write
		 * it.
		 * <li>{@code hasInputSignatureParam() == true} and the result is <em>present</em>: a signature was supplied <em>and</em> fully
		 * modeled. A replace-existing-signature decision can compare it against the inferred signature.
		 * <li>{@code hasInputSignatureParam() == true} and the result is <em>empty</em>: a signature was supplied but could not be fully
		 * modeled (an unsupported {@code TensorSpec} subtype such as {@code RaggedTensorSpec}/{@code SparseTensorSpec}—tracked by #524 and
		 * #533—or malformed content). It must be left as-is, never overwritten.
		 * </ul>
		 * An empty result therefore does <em>not</em> mean "no signature supplied"; callers must consult {@link #hasInputSignatureParam()}
		 * for that distinction. Both the keyword form {@code @tf.function(input_signature=[...])} and the positional form
		 * {@code @tf.function(None, [...])} are parsed.
		 *
		 * @return The parsed supplied input signature, or {@link Optional#empty} when none was supplied or its content could not be fully
		 *         modeled.
		 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/557">Issue 557</a>
		 */
		public Optional<InputSignature> getSuppliedInputSignature() {
			return this.suppliedInputSignature;
		}

		/**
		 * The AST expression node of the supplied {@code input_signature} value (the {@code [tf.TensorSpec(...)]} list/tuple, or the bare
		 * name referencing one; #834), or {@code null} when none was supplied. Always the node at the decorator site, never a resolved
		 * referent. Retained for reporting and for narrowing a broader literal signature (issue 808); a signature given by name is never
		 * edited.
		 *
		 * @return The supplied {@code input_signature} value node, or {@code null}.
		 */
		public exprType getSuppliedInputSignatureNode() {
			return this.suppliedInputSignatureNode;
		}

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter jit_compile.
		 *
		 * @return True iff this {@link decoratorsType} has parameter jit_compile.
		 */
		public boolean hasJitCompileParam() {
			return this.jitCompileParam;
		}

		/**
		 * True iff this {@link Function}'s {@link decoratorsType} has parameter reduce_retracing.
		 *
		 * @return True iff this {@link Function} has parameter reduce_retracing.
		 */
		public boolean hasReduceRetracingParam() {
			return this.reduceRetracingParam;
		}

		/**
		 * Parse the value of an {@code input_signature=...} argument (keyword or positional) into an {@link InputSignature}. The value must
		 * be a list or tuple of {@code tf.TensorSpec(...)} calls; each element is reduced to a {@link TensorType} via
		 * {@link #parseTensorSpec}. The parse is all-or-nothing: if any element cannot be fully modeled (an unsupported subtype, a
		 * non-{@code TensorSpec} call, or malformed content), the whole signature is dropped to {@link Optional#empty} rather than
		 * producing a partial signature that downstream replace-existing-signature logic could not trust. A well-formed empty list/tuple
		 * ({@code input_signature=[]}, a no-arg function) is itself fully modeled and parses to a present, empty {@link InputSignature}.
		 *
		 * @param value The expression bound to {@code input_signature}, whether by keyword or by position.
		 * @return The parsed signature, or {@link Optional#empty} if the value is not a list/tuple of fully modeled {@code TensorSpec}s.
		 */
		private static Optional<InputSignature> parseSuppliedInputSignature(exprType value) {
			exprType[] elements;
			if (value instanceof org.python.pydev.parser.jython.ast.List)
				elements = ((org.python.pydev.parser.jython.ast.List) value).elts;
			else if (value instanceof Tuple)
				elements = ((Tuple) value).elts;
			else
				return Optional.empty();

			// A well-formed empty list/tuple is `input_signature=[]` (a no-arg function); it parses to an empty—but present—signature
			// rather than dropping to empty, which the contract reserves for a supplied signature that cannot be modeled.
			List<TensorType> parameterTypes = new ArrayList<>(elements == null ? 0 : elements.length);
			if (elements != null)
				for (exprType element : elements) {
					Optional<TensorType> tensorType = parseTensorSpec(element);
					if (tensorType.isEmpty())
						return Optional.empty();
					parameterTypes.add(tensorType.get());
				}

			return Optional.of(InputSignature.ofSingles(parameterTypes));
		}

		/**
		 * Model the value supplied to {@code input_signature}: parse it directly when it is a literal list/tuple, and otherwise, when it is
		 * a bare name, resolve the name to the module-level literal it references (#834) and parse that instead. Resolution is single-level
		 * (a name whose referent is itself a name is not chased) and inherits {@link #parseSuppliedInputSignature}'s all-or-nothing
		 * contract: a name that does not resolve to a fully modeled literal leaves the signature unmodeled, exactly as before #834.
		 *
		 * @param value The expression bound to {@code input_signature}, whether by keyword or by position.
		 * @return The parsed signature, or {@link Optional#empty} if neither the value nor its unambiguous module-level referent is a fully
		 *         modeled literal.
		 */
		private Optional<InputSignature> modelSuppliedInputSignature(exprType value) {
			Optional<InputSignature> parsed = parseSuppliedInputSignature(value);

			if (parsed.isPresent() || !(value instanceof Name name))
				return parsed;

			return this.resolveModuleLevelLiteral(name).flatMap(HybridizationParameters::parseSuppliedInputSignature);
		}

		/**
		 * Resolve a bare name supplied as the {@code input_signature} value to the module-level literal it references. The resolution is
		 * deliberately conservative: it succeeds only when the name's identifier is bound exactly once in the entire containing module, by
		 * a single-target module-level assignment. Under that sole-binding rule, Python's scoping cannot bind the decorator expression to
		 * any other value: a decorator evaluates in its enclosing (class-body or module) scope, and with no competing binding anywhere,
		 * both fall back to the module-level one. Attribute stores (e.g. {@code self.x = ...}) and call-site keyword names are not name
		 * bindings and do not compete; reassignments, shadowing definitions, imports, loop targets, deletions, and parameters all count as
		 * competing bindings and decline the resolution.
		 *
		 * @param reference The bare name supplied as the {@code input_signature} value.
		 * @return The value of the module-level assignment the name references, or {@link Optional#empty} when the name does not resolve
		 *         unambiguously.
		 */
		private Optional<exprType> resolveModuleLevelLiteral(Name reference) {
			SimpleNode root = Function.this.getFunctionDefinition().getContainingModule();

			if (!(root instanceof Module module) || module.body == null)
				return Optional.empty();

			String identifier = reference.id;
			int[] bindings = { 0 };

			try {
				module.accept(new VisitorBase() {

					@Override
					protected Object unhandled_node(SimpleNode node) {
						// `Name` bindings cover assignment targets, augmented/named (walrus) stores, deletions, loop and
						// comprehension targets, and parameters; `NameTok` bindings cover function, class, import, global/nonlocal,
						// and match-pattern names. Call-site keyword names and attribute names are the two `NameTok` roles that are
						// not bindings.
						if (node instanceof Name name && identifier.equals(name.id) && name.ctx != expr_contextType.Load
								&& name.ctx != expr_contextType.AugLoad)
							++bindings[0];
						else if (node instanceof NameTok tok && identifier.equals(tok.id) && tok.ctx != name_contextType.KeywordName
								&& tok.ctx != name_contextType.Attrib)
							++bindings[0];

						return null;
					}

					@Override
					public void traverse(SimpleNode node) throws Exception {
						node.traverse(this);
					}
				});
			} catch (Exception e) {
				LOG.error("Failed to traverse the module containing " + Function.this + " while resolving a name-referenced input"
						+ " signature.", e);
				return Optional.empty();
			}

			if (bindings[0] != 1)
				return Optional.empty();

			// The sole binding must be a single-target module-level assignment to the identifier; its value is the resolution. If the
			// one binding sits anywhere else (e.g., inside a function, where it cannot feed the decorator), no such statement exists
			// and the resolution declines.
			for (stmtType statement : module.body)
				if (statement instanceof Assign assign && assign.targets != null && assign.targets.length == 1
						&& assign.targets[0] instanceof Name target && identifier.equals(target.id))
					return Optional.ofNullable(assign.value);

			return Optional.empty();
		}

		/**
		 * Parse a single {@code tf.TensorSpec(shape, dtype)} call into a {@link TensorType}. The call's callee must name {@code TensorSpec}
		 * exactly; {@code RaggedTensorSpec}/{@code SparseTensorSpec} and any other callee return {@link Optional#empty} because the current
		 * {@link InputSignature} model cannot represent them (tracked by #524 and #533). Both the positional form
		 * {@code TensorSpec(shape, dtype)} and the keyword form {@code TensorSpec(shape=..., dtype=...)} are accepted.
		 *
		 * @param element A candidate {@code TensorSpec} expression from the supplied list/tuple.
		 * @return The reduced {@link TensorType}, or {@link Optional#empty} if {@code element} is not a fully modeled {@code TensorSpec}
		 *         call.
		 */
		private static Optional<TensorType> parseTensorSpec(exprType element) {
			if (!(element instanceof Call))
				return Optional.empty();

			Call call = (Call) element;
			// `getRepresentationString` returns the trailing attribute, so `tf.TensorSpec` and a bare `TensorSpec` both yield
			// "TensorSpec"; `RaggedTensorSpec`/`SparseTensorSpec` yield their own names and are rejected below.
			if (!"TensorSpec".equals(NodeUtils.getRepresentationString(call.func)))
				return Optional.empty();

			exprType shapeExpr = argumentValue(call, 0, "shape");
			exprType dtypeExpr = argumentValue(call, 1, "dtype");
			if (shapeExpr == null || dtypeExpr == null)
				return Optional.empty();

			Optional<DType> dtype = parseDType(dtypeExpr);
			if (dtype.isEmpty())
				return Optional.empty();

			return parseShape(shapeExpr).map(shape -> new TensorType(dtype.get(), shape.orElse(null)));
		}

		/**
		 * Resolve a {@code TensorSpec} argument by either positional index or keyword name. Positional arguments take precedence, matching
		 * Python's binding rules; if no positional argument occupies {@code position}, the keyword arguments are searched for {@code name}.
		 *
		 * @param call The {@code TensorSpec} call.
		 * @param position The positional index of the argument.
		 * @param name The keyword name of the argument.
		 * @return The bound expression, or {@code null} when neither form supplies the argument.
		 */
		private static exprType argumentValue(Call call, int position, String name) {
			if (call.args != null && position < call.args.length)
				return call.args[position];

			if (call.keywords != null)
				for (keywordType keyword : call.keywords)
					if (keyword.arg instanceof NameTok && name.equals(((NameTok) keyword.arg).id))
						return keyword.value;

			return null;
		}

		/**
		 * Parse a {@code TensorSpec} shape expression into a dimension list. A list/tuple yields one {@link Dimension} per element:
		 * {@code None} becomes {@link DynamicDim#INSTANCE} and an integer literal becomes a {@link NumericDim}; any other element fails the
		 * parse. A bare {@code None} (i.e., {@code shape=None}) yields {@link Optional#empty} dims, the shape-&#8868; encoding
		 * {@link Function#inferSpec} and {@link InputSignature#toTensorSpecList} already use for unknown rank.
		 *
		 * @param shapeExpr The expression bound to the {@code shape} argument.
		 * @return An {@link Optional} holding the dimension list (empty inner {@link Optional} for {@code shape=None}), or
		 *         {@link Optional#empty} (outer) when the shape cannot be modeled.
		 */
		private static Optional<Optional<List<Dimension<?>>>> parseShape(exprType shapeExpr) {
			if (shapeExpr instanceof Name && "None".equals(((Name) shapeExpr).id))
				// Shape-⊤: unknown rank. Represented as null dims downstream.
				return Optional.of(Optional.empty());

			exprType[] elements;
			if (shapeExpr instanceof org.python.pydev.parser.jython.ast.List)
				elements = ((org.python.pydev.parser.jython.ast.List) shapeExpr).elts;
			else if (shapeExpr instanceof Tuple)
				elements = ((Tuple) shapeExpr).elts;
			else
				return Optional.empty();

			List<Dimension<?>> dimensions = new ArrayList<>(elements == null ? 0 : elements.length);
			if (elements != null)
				for (exprType element : elements) {
					if (element instanceof Name && "None".equals(((Name) element).id)) {
						dimensions.add(DynamicDim.INSTANCE);
						continue;
					}
					if (element instanceof Num) {
						try {
							dimensions.add(new NumericDim(Integer.valueOf(((Num) element).num.trim())));
							continue;
						} catch (NumberFormatException _) {
							return Optional.empty();
						}
					}
					return Optional.empty();
				}

			return Optional.of(Optional.of(dimensions));
		}

		/**
		 * Parse a {@code TensorSpec} dtype expression (e.g., {@code tf.float32} or a bare {@code float32}) into a {@link DType}. The
		 * trailing attribute name is upper-cased and resolved against {@link DType#valueOf}; this inverts {@link InputSignature}'s
		 * lower-casing of {@link DType#name()}. An unrecognized name yields {@link Optional#empty}.
		 *
		 * @param dtypeExpr The expression bound to the {@code dtype} argument.
		 * @return The resolved {@link DType}, or {@link Optional#empty} when the name is not a modeled dtype.
		 */
		private static Optional<DType> parseDType(exprType dtypeExpr) {
			String name = NodeUtils.getRepresentationString(dtypeExpr);
			if (name == null)
				return Optional.empty();
			try {
				DType dType = DType.valueOf(name.toUpperCase(Locale.ROOT));

				// UNKNOWN names no TensorFlow dtype, so a signature spelling it is one the parser cannot read.
				return dType == DType.UNKNOWN ? Optional.empty() : Optional.of(dType);
			} catch (IllegalArgumentException _) {
				return Optional.empty();
			}
		}
	}

	/**
	 * Remembered answers of {@link #allCreationsWithinClosure(MethodReference, InstanceKey, CallGraph)}. Only answers that do not depend on
	 * the order of the walk are kept: a {@code true}, found at a creating method in the closure, and a {@code false} from a walk begun at
	 * that method, which saw its whole closure. A {@code false} for a method reached inside another walk can come from a walk cut short
	 * where it re-entered a method still being walked, so it is not kept. Concurrent because functions may be processed in parallel.
	 */
	private static final Map<MethodReference, Map<InstanceKey, Map<CallGraph, Boolean>>> creationsCache = new ConcurrentHashMap<>();

	/**
	 * Per-node direct (non-transitive) mod sets, shared across {@link Function}s since the closure walks revisit the same nodes. Concurrent
	 * because functions may be processed in parallel.
	 */
	private static final Map<CGNode, Set<PointerKey>> directModCache = new ConcurrentHashMap<>();

	private static final ILog LOG = getLog(Function.class);

	public static final String PLUGIN_ID = FrameworkUtil.getBundle(Function.class).getSymbolicName();

	/**
	 * Containing {@link File}s that have had an import statement auto-injected during transformation, mapped to the bare TensorFlow names
	 * that injection brought into scope (always {@code function}, plus {@code TensorSpec} and the inferred signature's dtype constants when
	 * input-signature emission applies). The first hybridizable function in a file to need an injected import fixes the injected line;
	 * later functions in the same file reuse the recorded name set, so their emission gate ({@link #computeInputSignatureKeyword}) sees
	 * exactly what is in scope.
	 */
	private static Map<File, Set<String>> autoInjectedImportNames = new HashMap<>();

	/**
	 * Per containing {@link File}, the union of dtype constant names (e.g. {@code float32}, {@code int32}) required by the inferred input
	 * signatures of every function in the file that will be converted to hybrid. Computed by {@link #planAutoInjectedImports} before
	 * transformation so that {@link #convertToHybrid}'s auto-injected import line brings every such function's dtypes into scope, not just
	 * those of the first function processed in the file (#588).
	 */
	private static Map<File, Set<String>> fileInferredDTypeNames = new HashMap<>();

	/**
	 * Per containing {@link File}, the union of spec-type constructor names (e.g. {@code TensorSpec}, {@code RaggedTensorSpec}) required by
	 * the inferred input signatures of every function in the file that will be converted to hybrid. Computed by
	 * {@link #planAutoInjectedImports} alongside {@link #fileInferredDTypeNames} so that {@link #convertToHybrid}'s auto-injected import
	 * line brings every such function's spec types into scope: a ragged parameter needs {@code RaggedTensorSpec}, which {@code TensorSpec}
	 * being injected does not imply, so without this a ragged signature would be gated off emission and left with a bare {@code @function}
	 * (#524).
	 */
	private static Map<File, Set<String>> fileInferredSpecTypeNames = new HashMap<>();

	private static final String TF_FUNCTION_FQN = "tensorflow.python.eager.def_function.function";

	/**
	 * The FQN of {@code tf.custom_gradient}, above which a hybridizing {@code @tf.function} must go (#996).
	 */
	private static final String TF_CUSTOM_GRADIENT_FQN = "tensorflow.python.ops.custom_gradient.custom_gradient";

	/**
	 * The TensorFlow module name as it appears in Python {@code import} statements, used by {@link #getImportContext(IDocument)} to detect
	 * the import shape (e.g. {@code import tensorflow}, {@code import tensorflow as tf}, {@code from tensorflow import ...}).
	 */
	private static final String TENSORFLOW_MODULE = "tensorflow";

	/**
	 * True iff verbose output is desired.
	 */
	private static final boolean VERBOSE = false;

	/**
	 * True iff verbose output for an empty CG node set is desired.
	 */
	private static final boolean VERBOSE_NO_NODES = false;

	private static boolean allCreationsWithin(MethodReference methodReference, InstanceKey instanceKey, CallGraph callGraph) {
		int numCreations = 0;

		// for each creation site of the given instance.
		for (Iterator<Pair<CGNode, NewSiteReference>> it = instanceKey.getCreationSites(callGraph); it.hasNext();) {
			Pair<CGNode, NewSiteReference> creationSite = it.next();
			CGNode creationNode = creationSite.fst;
			NewSiteReference newSiteReference = creationSite.snd;

			// is this instance being created outside this function?
			if ((!creationNode.getMethod().getReference().equals(methodReference)
					&& !newSiteReference.getDeclaredType().equals(methodReference.getDeclaringClass())))
				return false;

			++numCreations;
		}

		if (numCreations == 0) // if there are no creations.
			// then, they can't be within this method.
			return false;

		return true;
	}

	private static boolean allCreationsWithinClosure(MethodReference methodReference, InstanceKey instanceKey, CallGraph callGraph) {
		Set<MethodReference> seen = Sets.newHashSet();
		return allCreationsWithinClosureInteral(methodReference, instanceKey, callGraph, seen);

	}

	private static boolean allCreationsWithinClosureInteral(MethodReference methodReference, InstanceKey instanceKey, CallGraph callGraph,
			Set<MethodReference> seen) {
		Map<InstanceKey, Map<CallGraph, Boolean>> cache2 = creationsCache.get(methodReference);

		if (cache2 != null) {
			Map<CallGraph, Boolean> cache3 = cache2.get(instanceKey);

			if (cache3 != null) {
				Boolean result = cache3.get(callGraph);

				if (result != null)
					return result;
			}
		}

		// A walk begun here sees the whole closure; one entered from another walk may have been cut where it re-entered a method on it.
		boolean complete = seen.isEmpty();
		boolean result = allCreationsWithinClosureInteral2(methodReference, instanceKey, callGraph, seen);

		if (result || complete)
			creationsCache.computeIfAbsent(methodReference, _ -> new ConcurrentHashMap<>())
					.computeIfAbsent(instanceKey, _ -> new ConcurrentHashMap<>()).put(callGraph, result);

		return result;
	}

	private static boolean allCreationsWithinClosureInteral2(MethodReference methodReference, InstanceKey instanceKey, CallGraph callGraph,
			Set<MethodReference> seen) {
		seen.add(methodReference);

		// check this function.
		if (allCreationsWithin(methodReference, instanceKey, callGraph))
			return true;

		// otherwise, check its callees.
		Set<CGNode> cgNodes = getNodes(methodReference, callGraph);

		if (cgNodes.isEmpty())
			throw new IllegalArgumentException("Can't find call graph nodes corresponding to: " + methodReference + ".");

		// Check the callees of every node of this reference. A shared synthetic summary (e.g., `tensorflow.data.map`) has one node
		// per callback context, each with a different callee, so a single node's successors miss the branch the analyzed function
		// actually reaches.
		for (CGNode node : cgNodes)
			for (Iterator<CGNode> succNodes = callGraph.getSuccNodes(node); succNodes.hasNext();) {
				CGNode next = succNodes.next();
				MethodReference reference = next.getMethod().getReference();

				if (!seen.contains(reference) && allCreationsWithinClosureInteral(reference, instanceKey, callGraph, seen))
					return true;
			}

		return false;
	}

	public static void clearCaches() {
		creationsCache.clear();
		directModCache.clear();
		Parameter.clearCaches();
		TensorTypeIndex.clearCaches();
		autoInjectedImportNames.clear();
		fileInferredDTypeNames.clear();
		fileInferredSpecTypeNames.clear();
		NumpyParameterFlowAnalysis.clearCaches();
		LayerBuildAnalysis.clearCaches();
	}

	/**
	 * Pre-computes, per file, the union of spec-type constructor names and dtype constants required by the inferred input signatures of the
	 * functions about to be converted to hybrid or reconfigured, so {@link #convertToHybrid} and {@link #reconfigure} can auto-inject a
	 * single {@code from tensorflow import ...} line covering all of them (issue 1018). Without it, the first hybridizable function
	 * processed in an import-less file fixes the injected line to its own spec types and dtypes, and a later function needing a different
	 * dtype (#588) or a {@code RaggedTensorSpec} (#524) is gated off emission and left with a bare {@code @function} (follow-up to #574).
	 * Reads the memoized inferred signatures via {@link #getInferredInputSignature}; it never triggers inference, so it adds no
	 * per-parameter INFOs. Call it once before transforming a batch of functions.
	 *
	 * @param functions The functions about to be transformed.
	 */
	public static void planAutoInjectedImports(Collection<Function> functions) {
		for (Function function : functions) {
			if (!(function.getTransformations().contains(CONVERT_TO_HYBRID) || function.getTransformations().contains(RECONFIGURE))
					|| !function.getInferInputSignatures())
				continue;

			function.getInferredInputSignature().ifPresent(sig -> {
				File file = function.getContainingFile();
				fileInferredDTypeNames.computeIfAbsent(file, k -> new TreeSet<>()).addAll(sig.requiredDTypeNames());
				fileInferredSpecTypeNames.computeIfAbsent(file, k -> new TreeSet<>()).addAll(sig.requiredSpecTypeNames());
			});
		}
	}

	/**
	 * Returns true iff the given {@link InstanceKey} takes on primitive values: it is a primitive constant, or a list, a tuple or a dict
	 * with an element that takes one on. Any other object is keyed by {@code tf.function} by its identity, so its fields are not examined
	 * (#1048). That includes an object of a library class that Ariadne models, which is keyed by its identity too (#1047), such as a
	 * tensor, whatever {@code int} it was built from (wala/ML#451). A Python scalar of unknown value, the engine's one key per scalar type
	 * (wala/ML#1148), counts wherever a constant does.
	 *
	 * @param instanceKey The {@link InstanceKey} in question.
	 * @param ignoreBooleans True iff boolean values should not be considered.
	 * @param pointerAnalysis The {@link PointerAnalysis} corresponding to the given {@link InstanceKey}.
	 * @param monitor To monitor progress.
	 * @return True iff the given {@link InstanceKey} takes on primitive values according to the given {@link PointerAnalysis}.
	 */
	private static boolean containsPrimitive(InstanceKey instanceKey, boolean ignoreBooleans, PointerAnalysis<InstanceKey> pointerAnalysis,
			IProgressMonitor monitor) {
		return containsPrimitive(instanceKey, ignoreBooleans, pointerAnalysis, new HashSet<>(), monitor);
	}

	private static boolean containsPrimitive(InstanceKey instanceKey, boolean ignoreBooleans, PointerAnalysis<InstanceKey> pointerAnalysis,
			Set<InstanceKey> seen, IProgressMonitor monitor) {
		SubMonitor subMonitor = SubMonitor.convert(monitor, "Examining instance...", 1);

		seen.add(instanceKey);

		if (isPythonScalarKey(instanceKey) || instanceKey instanceof ConstantKey<?>) {
			subMonitor.done();
			return isPrimitiveValue(instanceKey, ignoreBooleans);
		} else if (instanceKey instanceof AllocationSiteInNode || instanceKey instanceof ScopeMappingInstanceKey
				|| instanceKey instanceof ConcreteTypeKey) {
			InstanceKey instanceKeyToProcess;

			if (instanceKey instanceof AllocationSiteInNode || instanceKey instanceof ScopeMappingInstanceKey)
				instanceKeyToProcess = getAllocationSiteInNode(instanceKey);
			else // it's a ConcreteTypeKey.
				instanceKeyToProcess = instanceKey; // use the original.

			IClass concreteType = instanceKeyToProcess.concreteType();

			// `tf.function` keys a list, a tuple or a dict by its contents but any other object by its identity, so a primitive field of
			// such an object never causes a retrace (#1048). Only the elements of a list, a tuple or a dict are examined. That
			// covers an object of a library class that Ariadne models too, such as an optimizer whose model stores its learning rate
			// (#1047).
			if (!isKeyedByContents(concreteType)) {
				subMonitor.done();
				return false;
			}

			Collection<IField> allInstanceFields = concreteType.getAllInstanceFields();

			subMonitor.beginTask("Examining fields...", allInstanceFields.size());

			for (IField field : allInstanceFields) {
				InstanceFieldPointerKey instanceFieldKey = (InstanceFieldPointerKey) pointerAnalysis.getHeapModel()
						.getPointerKeyForInstanceField(instanceKeyToProcess, field);
				OrdinalSet<InstanceKey> instanceFieldPointsToSet = pointerAnalysis.getPointsToSet(instanceFieldKey);

				subMonitor.beginTask("Examining instance field instances...", instanceFieldPointsToSet.size());

				for (InstanceKey key : instanceFieldPointsToSet)
					if (!seen.contains(key) && containsPrimitive(key, ignoreBooleans, pointerAnalysis, seen, subMonitor.split(1))) {
						subMonitor.done();
						return true;
					}

				subMonitor.worked(1);
			}
		} else
			throw new IllegalArgumentException("Not expecting: " + instanceKey.getClass());

		subMonitor.done();
		return false;
	}

	/**
	 * Returns true iff the given {@link InstanceKey} is a primitive constant: a {@link ConstantKey} with a value other than {@code None}. A
	 * Python value the engine represents without a constant is not one.
	 *
	 * @param instanceKey The {@link InstanceKey} in question.
	 * @param ignoreBooleans True iff boolean values should not be considered.
	 * @return True iff the given {@link InstanceKey} is a constant whose value is a primitive.
	 */
	static boolean isPrimitiveConstant(InstanceKey instanceKey, boolean ignoreBooleans) {
		if (!(instanceKey instanceof ConstantKey<?> constantKey))
			return false;

		Object constantValue = constantKey.getValue();

		if (constantValue == null)
			return false;

		LOG.info("Found constant value: " + constantValue + ".");

		boolean foundBooleanValue = constantValue.equals(TRUE) || constantValue.equals(FALSE);

		// It's a primitive unless it's a boolean value and we are ignoring booleans.
		return !foundBooleanValue || !ignoreBooleans;
	}

	/**
	 * Returns true iff the given {@link InstanceKey} is a Python primitive: a primitive constant per
	 * {@link #isPrimitiveConstant(InstanceKey, boolean)}, or a Python {@code int}, {@code float} or {@code bool} of unknown value, which
	 * the engine represents by one key per type (wala/ML#1148).
	 *
	 * @param instanceKey The {@link InstanceKey} in question.
	 * @param ignoreBooleans True iff boolean values should not be considered.
	 * @return True iff the given {@link InstanceKey} is a primitive constant or a Python scalar.
	 */
	static boolean isPrimitiveValue(InstanceKey instanceKey, boolean ignoreBooleans) {
		if (isPythonScalarKey(instanceKey))
			return !ignoreBooleans || !instanceKey.concreteType().getReference().equals(PythonTypes.PYTHON_BOOL);

		return isPrimitiveConstant(instanceKey, ignoreBooleans);
	}

	/**
	 * True iff {@code tf.function} keys an argument of the given class by its contents rather than by its identity: the class is a list, a
	 * tuple or a dict, as the engine's types decide. An object of any other class is keyed by its identity, so its fields never enter the
	 * trace key (https://www.tensorflow.org/guide/function#rules_of_tracing). Of the engine's other containers, an {@code enumerate} object
	 * is keyed by its identity. A set isn't keyed at all: passing one makes the call raise, whatever it holds, which
	 * {@link PreconditionFailure#HAS_UNCROSSABLE_BOUNDARY_VALUES} refuses on its own
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1184), so its elements aren't examined here.
	 *
	 * @param type The class in question.
	 * @return True iff the given class is a list, a tuple or a dict.
	 */
	private static boolean isKeyedByContents(IClass type) {
		TypeReference reference = type.getReference();
		return Util.isSequenceType(reference) || PythonTypes.dict.equals(reference);
	}

	/**
	 * Get the {@link CallGraph} nodes corresponding to the given {@link MethodReference}.
	 *
	 * @param methodReference The method to search for.
	 * @param callGraph The {@link CallGraph} to search.
	 * @return The nodes in the {@link CallGraph} corresponding to this {@link Function}.
	 * @apiNote There can be multiple nodes for a single {@link Function} under the current representation.
	 */
	private static Set<CGNode> getNodes(MethodReference methodReference, CallGraph callGraph) {
		Set<CGNode> nodes = callGraph.getNodes(methodReference);

		if (nodes.isEmpty()) {
			LOG.error("Can't get call graph nodes for: " + methodReference + ".");

			if (VERBOSE_NO_NODES) {
				LOG.info("Method reference is: " + methodReference + ".");
				LOG.info("Call graph nodes:\n" + callGraph.stream().map(Objects::toString).collect(Collectors.joining("\n")));
			}
		}

		LOG.info("Found " + nodes.size() + " node(s) corresponding to: " + methodReference + ".");

		if (VERBOSE)
			LOG.info("Nodes:\n" + nodes.stream().map(Objects::toString).collect(Collectors.joining("\n")));

		return nodes;
	}

	/**
	 * Whether a decorator is {@code tf.function} at run time.
	 */
	private enum Hybridity {

		/** The decorator is {@code tf.function}. */
		HYBRID,

		/** The decorator may be {@code tf.function} or something else, by which of its name's bindings runs. */
		CONDITIONALLY_HYBRID,

		/**
		 * The decorator's name is bound by an assignment that can't be followed to what it binds, such as one of a call's result, and by no
		 * binding found to be {@code tf.function}, so whether it is {@code tf.function} isn't known.
		 */
		UNDETERMINABLE,

		/** The decorator isn't {@code tf.function}. */
		NOT_HYBRID
	}

	/**
	 * Whether the given decorator is a hybridization decorator: {@code tf.function}, spelled directly or through names the program binds to
	 * it (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1364). A decorator whose FQN isn't {@code tf.function}'s is
	 * followed through each assignment PyDev finds of its name, such as {@code function = tf.function} in another module
	 * ({@link Util#getBoundFullyQualifiedNames}). It is {@code tf.function} when every binding found is, and may be when only some are, as
	 * when the branches of an {@code if} bind the name to {@code tf.function} and to another function. When no binding found is
	 * {@code tf.function} but an assignment found can't be followed, such as one of a call's result, whether it is isn't known. A decorator
	 * with no definition at all isn't followed: its lookup throws.
	 *
	 * @param decorator The {@link decoratorsType} in question.
	 * @param containingModuleName The name of the module where the decorator is used.
	 * @param containingFile The {@link File} where the containingModuleName is defined.
	 * @param selection The {@link PySelection} containing the decorator.
	 * @param nature The {@link IPythonNature} to use.
	 * @param monitor The IProgressMonitor to use.
	 * @return Whether the decorator is {@code tf.function}.
	 * @throws AmbiguousDeclaringModuleException If the definition of the decorator is ambiguous.
	 * @throws BadLocationException When the containing entities cannot be parsed.
	 * @throws NoDeclaringModuleException When a declaring module can't be found.
	 */
	private static Hybridity getHybridity(decoratorsType decorator, String containingModuleName, File containingFile, PySelection selection,
			IPythonNature nature, IProgressMonitor monitor)
			throws BadLocationException, AmbiguousDeclaringModuleException, NoDeclaringModuleException {
		String decoratorFQN = Util.getFullyQualifiedName(decorator, containingModuleName, containingFile, selection, nature, monitor);

		LOG.info("Found decorator: " + decoratorFQN + ".");

		// if this function is decorated with "tf.function."
		if (decoratorFQN.equals(TF_FUNCTION_FQN))
			return Hybridity.HYBRID;

		// A generated decorator names no definition to follow.
		if (Util.isGenerated(decorator))
			return Hybridity.NOT_HYBRID;

		Set<String> bound = Util.getBoundFullyQualifiedNames(Util.getExpressionFromFunction(decorator), selection, containingModuleName,
				containingFile, nature, monitor);

		if (!bound.contains(TF_FUNCTION_FQN)) {
			LOG.info(decoratorFQN + " is bound to: " + bound + ", none of which is " + TF_FUNCTION_FQN + ".");
			// An assignment of the name that can't be followed may bind it to tf.function, as `functools.partial(tf.function, ...)` does.
			return bound.contains(Util.UNFOLLOWED_BINDING) ? Hybridity.UNDETERMINABLE : Hybridity.NOT_HYBRID;
		}

		LOG.info(decoratorFQN + " is bound to: " + bound + ".");
		return bound.size() == 1 ? Hybridity.HYBRID : Hybridity.CONDITIONALLY_HYBRID;
	}

	private boolean alwaysFollowTypeHints;

	/**
	 * True iff tensor contexts should be considered.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/229">Issue 229</a>
	 */
	private boolean useSpeculativeAnalysis;

	/**
	 * True iff the refactoring should emit an inferred {@code input_signature} keyword into the generated decorator.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/563">Issue 563</a>
	 */
	private boolean inferInputSignatures;

	/**
	 * True iff this {@link Function} declares a rest-keyword ({@code **kwargs}) parameter. Read off the declaration in the constructor,
	 * since an {@code input_signature} makes that slot inert and the reduction must decline rather than describe it (#902).
	 */
	private final boolean variableKeywordParameter;

	/**
	 * Whether a keyword argument can reach this {@link Function}'s rest-keyword ({@code **kwargs}) parameter, where an
	 * {@code input_signature} would make it raise (#1397). {@code TRUE} for a Keras {@code call} override, since Keras passes
	 * {@code training} itself, and otherwise when a call site passes a keyword no named parameter takes or unpacks a mapping into the call.
	 * {@code FALSE} when every call site was examined and none does. {@code null} when the function declares no such parameter, or its call
	 * sites could not all be examined. Populated by {@link #inferKeywordReachingVariableKeywordParameter}.
	 */
	private Boolean keywordReachesVariableKeywordParameter;

	/**
	 * True iff this {@link Function} declares a rest-positional ({@code *args}) parameter. Read off the declaration in the constructor,
	 * like {@link #variableKeywordParameter}, since whether the function takes arguments needs only whether the slot exists (#1329).
	 */
	private final boolean variablePositionalParameter;

	/**
	 * Memoizes {@link #inferInputSignature()}. {@code null} means "not yet computed"; once computed, holds the {@link InferenceResult} so
	 * the per-parameter INFOs the computation emits as a side effect are added at most once, regardless of how many call sites request the
	 * signature in a single pass (analysis, import injection, and the transform paths all ask for it).
	 */
	private InferenceResult inferredInputSignature;

	/**
	 * Memoizes {@link #getDefinitionOrdinal()}. {@code null} means "not yet computed". The ordinal is a function of the containing module's
	 * AST, which does not change while this {@link Function} exists, so computing it once per function rather than once per caller is
	 * behaviour-preserving.
	 * <p>
	 * It is memoized because the accessor walks the WHOLE containing module, and {@code buildAttributeColumnValues} calls it while building
	 * the primary key columns that every emitted CSV shares. Unmemoized that is one full module walk per row of every file, for a value
	 * fixed per function, so the cost scales as rows times module size and the largest modules are the ones with the most rows (#960).
	 * <p>
	 * DELIBERATELY NOT RESET by {@link #computeHybridization(IProgressMonitor)} alongside {@code hybridDecorator} and
	 * {@code hybridizationParameters}, and the asymmetry is intentional rather than an oversight. Those two are reset because they are
	 * derived from the decorators that method re-reads, so a stale value could survive a re-computation that changed them. This one is
	 * derived from the set of {@code FunctionDef}s in the module, which that method cannot change: it discovers decorators, and decorator
	 * discovery neither adds, removes, nor reorders definitions. Resetting it there would discard a provably valid cache and reintroduce
	 * the per-row module walk this field exists to remove.
	 * <p>
	 * The stronger reason not to reset, which does not rest on predicting whether the definition set can change: resetting would not help
	 * if it did. Anything adding, removing, or reordering definitions mid-lifetime invalidates {@link #getBeginningLineNumber()} and every
	 * other cached derivation on this object at the same moment, so clearing this one field would remove a single symptom of a broken
	 * invariant and leave the rest. Memoizing therefore does not weaken the assumption {@link #getDefinitionOrdinal()} already documents
	 * for the value itself, because a change violating it invalidates the ordinal whether or not it was cached.
	 */
	private Integer definitionOrdinal;

	/**
	 * Per-parameter blocking reasons from the last {@link #computeInputSignature()} run, in parameter declaration order, each parameter's
	 * reasons in the order the dispatch found them. Empty when inference produced a signature, was never run, or was blocked at the
	 * function level by {@link InferenceResult.AbsenceReason#SPECULATIVE_TENSOR_PARAMETER} (where no parameter is the blocker). Where
	 * {@link #getInferredInputSignatureAbsenceReason()} reports only the first blocking reason for the whole function, this retains every
	 * reason of every blocking parameter for read-only per-parameter reporting (e.g. the evaluator); see
	 * {@link #getBlockingParameterReasons()}.
	 */
	private Map<Parameter, Set<AbsenceReason>> blockingParameterReasons = new LinkedHashMap<>();

	/**
	 * The per-parameter reduced spec entries from the last successful {@link #computeInputSignature()} run, in declaration order over the
	 * spec-contributing parameters. Empty until inference produces a signature. Retained so consumers can attribute the reduced spec's
	 * entries to their {@link Parameter}s (the unresolved statically-read-axis precondition; issue 811).
	 */
	private Map<Parameter, InputSignature.SpecEntry> inferredSpecByParameter = Map.of();

	/**
	 * The deletions of supplied default arguments the inferred signature needs, one per supplying call of each parameter it omits only
	 * because those calls pass exactly the default (#1323). Empty until a signature is inferred.
	 */
	private List<SuppliedDefaultDeletion.Deletion> suppliedDefaultDeletions = List.of();

	/** The parameters the inferred signature omits by deleting their supplied defaults (#1323). Empty until a signature is inferred. */
	private List<Parameter> deletedDefaultParameters = List.of();

	/** Whether {@link #transform()} wrote the inferred signature into the decorator, which the deletions accompany. */
	private boolean inferredSignatureEmitted;

	/**
	 * True iff a parameter axis that this {@link Function}'s body (transitively) reads statically and consumes where a Python integer is
	 * required is left unresolved (wildcard) by the inferred input signature, so emitting that signature would break the function at trace
	 * time. {@code false} when no signature would be emitted (inference off or absent) or every such axis is concrete; {@code null} when it
	 * could not be determined (no call-graph node), in which case the precondition does not block. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/811.
	 */
	private Boolean hasUnresolvedStaticallyReadAxes;

	/**
	 * The statically read shape surfaces {@link #computeUnresolvedStaticallyReadAxes} collected over this function's call-graph nodes, kept
	 * so that narrowing a supplied input signature can ask whether it changes a shape the function reads (issue 808). {@code null} when the
	 * reads were not computed or could not be determined.
	 */
	private StaticShapeReadAnalysis.StaticShapeReads staticShapeReads;

	/**
	 * The kind of argument a reachable call site passes a parameter, which decides what a dtype disagreement with a supplied input
	 * signature does at runtime (issue 808). On the pinned TensorFlow, a tensor of the wrong dtype raises, while a NumPy array is silently
	 * cast to the declared dtype in either direction. Other values, such as Python lists and scalars, raise or are cast depending on the
	 * direction.
	 */
	enum ArgumentKind {
		/** The argument is a tensor produced by a TensorFlow operation. */
		TENSOR,

		/** The argument is a NumPy array. */
		NUMPY,

		/**
		 * The argument's kind is not decided: it is not tensor-typed at all (a Python list or scalar, say), it is a parameter passed
		 * through from the caller, or its provenance is mixed.
		 */
		UNKNOWN
	}

	/**
	 * The kinds of argument each non-{@code self} parameter receives at this function's reachable call sites, computed by
	 * {@link #computeArgumentKinds} (issue 808). {@code null} until computed.
	 */
	private Map<Parameter, Set<ArgumentKind>> argumentKinds;

	/**
	 * Whether this function is part of an interface the program exports through a SavedModel or a TensorFlow Lite conversion, computed by
	 * {@link #computeExported} (issue 808). {@code null} until computed.
	 */
	private Boolean exported;

	/**
	 * Whether this function is reached through {@code tf.distribute.Strategy.run} (issue 928). {@code null} until computed.
	 */
	private Boolean replicaInvoked;

	/**
	 * Whether this function is exported as a SavedModel serving signature, computed by {@link #computeSavedModelSignature} (issue 1352).
	 * {@code null} until computed.
	 */
	private Boolean savedModelSignature;

	/**
	 * What each positional, non-{@code self} parameter receives as a Python scalar, joined over this function's nodes, computed by
	 * {@link #computeScalarDTypes} for a function exported as a SavedModel signature (issue 1352). Empty until computed.
	 */
	private Map<Parameter, ScalarDType> scalarDTypes = Map.of();

	/**
	 * Whether each required, positional, non-{@code self} parameter not classified as a tensor receives only values TensorFlow converts to
	 * a tensor under an {@code input_signature}, computed by {@link #computeConvertibleParameters} (issue 1400). Empty until computed.
	 */
	private Map<Parameter, Boolean> convertibleParameters = Map.of();

	/**
	 * Whether this function's enclosing class transitively extends the Keras {@code Layer} or {@code Model} class as the engine models it,
	 * computed by {@link #computeExtendsKerasCallableClass(CallGraph)} (issue 1099). False until computed, when not a method, and when the
	 * walk finds no such class.
	 */
	private boolean extendsKerasCallableClass;

	/**
	 * True iff this {@link Function}'s body snapshots a model's variable collection before the model's first invocation in the body and
	 * feeds the snapshot to an optimizer or gradient computation, which raises under {@code tf.function} tracing when slot creation lands
	 * on the variable-lifting re-trace. {@code null} when it could not be determined (no call-graph node), in which case the precondition
	 * does not block. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/822.
	 */
	private Boolean hasStaleVariableReads;

	/**
	 * True iff every known call path to this {@link Function} is dominated by a hybridized caller, so its computation is already traced and
	 * hybridizing it may add no benefit. Advisory-only (phase 1 of issue 767): consulted for an INFO on the P1 path and the evaluator's
	 * measurement column, never for a decision. {@code null} until the processor's project-wide caller-coverage pass assigns it. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/767.
	 */
	private Boolean callerCovered;

	/**
	 * True iff this {@link Function}'s body iterates a parameter-derived, tensor-typed value, which raises under {@code tf.function}
	 * tracing once the parameter is symbolic. {@code null} when it could not be determined (no call-graph node), in which case the
	 * precondition does not block. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/830.
	 */
	private Boolean hasTensorParameterIteration;

	/**
	 * True iff this {@link Function}'s body stores into a parameter-derived, tensor-typed value by subscript, which a symbolic tensor does
	 * not support under {@code tf.function} tracing. {@code null} when it could not be determined (no call-graph node), in which case the
	 * precondition does not block. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1098.
	 */
	private Boolean hasTensorParameterItemAssignment;

	/**
	 * True iff this {@link Function}'s body passes a parameter-derived, tensor-typed value as {@code tf.constant}'s {@code value}, which
	 * {@code tf.constant} rejects once tracing makes the value symbolic. {@code null} when it could not be determined (no call-graph node),
	 * in which case the precondition does not block. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1169.
	 */
	private Boolean hasTensorParameterConstant;

	/**
	 * True iff this {@link Function}'s body appends to a Python list in a loop AutoGraph stages as a {@code tf.while_loop}, and reads the
	 * list after the loop, which reaches into the loop's graph once traced. {@code null} when it could not be determined (no call-graph
	 * node), in which case the precondition does not block. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1350.
	 */
	private Boolean readsListAppendedInTensorLoop;

	/**
	 * This {@link Function}'s call-graph nodes reached only from expected-failure call sites (a call inside {@code assertRaises} or
	 * {@code pytest.raises}), whose evidence a specification must not be derived from (#888). Empty when none is, when the question was not
	 * asked, or when every node is guarded, in which case nothing is excluded: a function called only from expected-failure tests would
	 * otherwise lose its tensor-parameter classification, which moves preconditions rather than signatures and is out of scope here.
	 */
	private Set<CGNode> expectedFailureNodes = Set.of();

	/**
	 * For each call-graph node of this {@link Function} reached only from guarded call sites, the guards around each guarded call reaching
	 * it, one list per call: the expected-failure guards, and for an eager function also the {@code except} clauses (#1014). Unlike
	 * {@link #expectedFailureNodes}, it is kept with inference off and when every node is guarded. Read to tell whether the guard admits
	 * the exception an inferred signature raises when it rejects the argument a declared failure passes (#1005), and whether a guard
	 * dispatches differently on the exception tracing raises in place of the body's (#1014).
	 */
	private Map<CGNode, List<List<ExpectedFailureContextAnalysis.Guard>>> callGuards = Map.of();

	/**
	 * What a {@code try} statement in this eager function's own body dispatches on, around a call that may run a TensorFlow operation, that
	 * converting the function changes, rendered for the status message; empty when there is none or it was not computed (#1014).
	 */
	private Optional<String> bodyHandlerChange = Optional.empty();

	/**
	 * For each node of {@link #callGuards}, what the guarded call passes each parameter, by declaration index, read from the parameter's
	 * points-to set there. The exception a specification raises depends on it as much as on the specification (#1005).
	 */
	private Map<CGNode, Map<Integer, GuardedArgument>> guardedArgumentKinds = Map.of();

	/**
	 * What a declared failure passes a parameter, by the objects its points-to set holds in the expected-failure node (#1005).
	 */
	private enum GuardedArgument {
		/** Nothing but tensors, the only kind that may conform to a {@code TensorSpec}. */
		TENSORS,

		/** A list or tuple, possibly beside other values. */
		SEQUENCE,

		/** A dict, set, or other non-sequence container, possibly beside other values. */
		NON_SEQUENCE_CONTAINER,

		/** Anything else: {@code None}, a number, a string, an object, a tensor beside one of these, or nothing at all. */
		OTHER
	}

	/** The type-name prefix of the TensorFlow objects a parameter's points-to set holds when it is passed a tensor. */
	private static final String TENSORFLOW_TYPE_NAME_PREFIX = "Ltensorflow/";

	/**
	 * True iff some call site of this {@link Function} passes a Keras symbolic tensor ({@code KerasTensor}), which {@code tf.function}
	 * refuses outright, so the decorator raises before anything is traced. {@code null} when it could not be determined (no call-graph
	 * node, or a caller whose arguments are invisible), in which case the precondition does not block. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/887.
	 */
	private Boolean hasKerasSymbolicArguments;

	/**
	 * True iff a value crossing this {@link Function}'s {@code tf.function} boundary does not cross it unchanged: a returned
	 * {@code tf.Variable} or {@code tf.TensorArray}, which is converted to a tensor, or a {@code tf.TensorSpec} or a set a call site
	 * passes, which makes the call raise, directly or inside a list, tuple, or dictionary. {@code null} when it could not be determined, in
	 * which case the precondition does not block. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1075 and
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1184.
	 */
	private Boolean hasUncrossableBoundaryValues;

	/**
	 * True iff this {@link Function} may return a Python primitive, which {@code tf.function} converts to a tensor (issue 1117); null if
	 * undetermined.
	 */
	private Boolean returnsPrimitive;

	/**
	 * True iff some call site of this {@link Function} uses its result (issue 1117); false if none does; null if undetermined.
	 */
	private Boolean hasUsedResults;

	/**
	 * True iff this {@link Function} may return a {@code tf.TensorShape}, which {@code tf.function} rejects or converts to a tensor (issue
	 * 1293); null if undetermined.
	 */
	private Boolean returnsTensorShape;

	/**
	 * True iff this {@link Function}'s body, or code it calls, calls {@code tf.reshape} with a shape operand that may be rank 0
	 * ({@link ScalarShapeReshapeAnalysis}); null if undetermined, in which case the precondition does not block.
	 */
	private Boolean reshapesWithScalarShape;

	/**
	 * True iff a shape known only as a tensor value crosses this {@link Function}'s boundary, inbound or outbound
	 * ({@link ShapeValueBoundaryAnalysis}); null if undetermined, in which case the precondition does not block.
	 */
	private Boolean passesShapeValueAcrossBoundary;

	/**
	 * True iff this {@link Function}'s body, or code it calls, may create a Keras layer's variables, as a layer's first call does
	 * ({@link LayerBuildAnalysis}); null if undetermined, in which case the precondition does not block.
	 */
	private Boolean mayBuildLayers;

	/**
	 * True iff this {@link Function}'s receiver is known to be a Keras model, false iff it is known not to be one, null if unknown,
	 * including when this {@link Function} is no instance method ({@link LayerBuildAnalysis}). Of the functions that may build a layer,
	 * only an instance method whose receiver is a known model is exempt from the precondition.
	 */
	private Boolean receiverIsModel;

	/**
	 * The shape of layer building for which this {@link Function} is refused ({@link LayerBuildAnalysis}), null if none holds or it was not
	 * checked. Only a function that may build a layer and whose receiver isn't known to be a model is checked.
	 */
	private LayerBuildShape layerBuildShape;

	/** Where {@link #layerBuildShape} occurs, for the status message; null when {@link #layerBuildShape} is. */
	private String layerBuildDetail;

	/**
	 * True iff this {@link Function}'s body, or code it calls, reads a tensor-typed or scalar-valued field of an object that another
	 * function rebinds outside the {@code __init__} or Keras {@code build} that sets the object up, so a trace would capture the field's
	 * first value. {@code null} when it could not be determined, in which case the precondition does not block. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1076.
	 */
	private Boolean hasReboundStateReads;

	/**
	 * A description of the write that rebinds a field this {@link Function} reads, naming the field and the write's location, when
	 * {@link #hasReboundStateReads} is true; {@code null} otherwise.
	 */
	private String reboundStateWrite;

	/**
	 * True iff some parameter's direct consumers impose more than one concrete eager-effective dtype, so no single input signature
	 * reproduces eager coercion (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/861, Case 1). {@code null} when it
	 * could not be determined (no call-graph node), in which case the precondition does not block.
	 */
	private Boolean hasConflictingEagerDtypeCoercions;

	/**
	 * True iff a NumPy array some call site passes for a parameter has an element, read by a subscript, that the body combines with a value
	 * of another dtype (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1111). {@code null} when it could not be
	 * determined (no call-graph node), in which case the precondition does not block.
	 */
	private Boolean hasNumpyElementDtypeCoercions;

	/**
	 * True iff some call site receives a NumPy array from this function: the engine gives the call's result a NumPy-only origin
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1199). {@code null} when it could not be determined (no
	 * call-graph node), in which case the precondition does not block.
	 */
	private Boolean returnsNumpyArray;

	/**
	 * Per-{@link Parameter} eager-effective dtype pins: a parameter maps here when its direct consumers impose exactly one concrete dtype
	 * that differs from the parameter's own dtype evidence, and the emitted spec's dtype is substituted accordingly (the repair direction
	 * of https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/861, Case 1).
	 */
	private Map<Parameter, DType> eagerEffectiveDtypePins = new HashMap<>();

	/**
	 * The parameters whose applied dtype coercion resolves as {@link Resolution#CHANGED}, i.e. those the run feeds a dtype their consumers
	 * do not impose. Distinct from {@link #eagerEffectiveDtypePins}, which compares a parameter's REPORTED dtype against the imposition and
	 * is therefore empty for an operator spelling by construction: the analysis applies that coercion and reports its result, so the two
	 * agree and the divergence with the FED dtype stays invisible (wala/ML#838).
	 */
	private Set<Parameter> changedDtypeCoercions = new HashSet<>();

	/**
	 * The {@link FunctionDefinition} representing this {@link Function}.
	 */
	private FunctionDefinition functionDefinition;

	/**
	 * True iff this {@link Function} has Python side-effects.
	 */
	private Boolean hasPythonSideEffects;

	/**
	 * This {@link Function}'s associated hybridization parameters.
	 */
	private Function.HybridizationParameters hybridizationParameters;

	/**
	 * The hybrid decorator found on this {@link Function} during {@link #computeHybridization(IProgressMonitor)}, or {@code null} if no
	 * hybrid decorator was found (or hybridization has not yet been computed). Cached so that {@code
	 * HybridizationParameters.computeParameters} can reuse the result rather than re-running the per-decorator {@code isHybrid} probe
	 * (which is the slow part of decorator analysis: it walks selections, modules, and natures). If the function carries multiple hybrid
	 * decorators (unusual; stacking {@code @tf.function} is not semantically valid in TF), the last one in source order wins, matching the
	 * legacy behaviour of {@code computeParameters}. Tracks #118.
	 */
	private decoratorsType hybridDecorator;

	/**
	 * True iff {@link #hybridDecorator} may be {@code tf.function} or something else, by which of its name's bindings runs, such as an
	 * alias that one branch of an {@code if} binds to {@code tf.function} and the other to another function (issue 1364).
	 */
	private boolean conditionallyHybrid;

	/**
	 * A decorator of this {@link Function} whose name is bound by an assignment that can't be followed to what it binds, such as
	 * {@code function = functools.partial(tf.function, jit_compile=True)}, and by no binding found to be {@code tf.function}, or
	 * {@code null} if there is none (issue 1364). Whether it is {@code tf.function} isn't known.
	 */
	private decoratorsType undeterminableDecorator;

	/**
	 * Why a decorator's name can't be resolved, for the {@link Information#UNRESOLVED_DECORATOR} entry, keyed by the exception the lookup
	 * throws.
	 */
	private static final Map<Class<? extends Exception>, String> UNRESOLVED_DECORATOR_CAUSES = Map.of(
			AmbiguousDeclaringModuleException.class, "its definition is found in more than one module", NoDeclaringModuleException.class,
			"no definition of it is found", NoTextSelectionException.class, "no text selection covers it", BadLocationException.class,
			"its location in the source is invalid");

	/**
	 * The decorators of this {@link Function} whose unresolvable names have already been recorded as
	 * {@link Information#UNRESOLVED_DECORATOR} entries, so that a decorator more than one lookup fails to resolve is recorded once (#1121).
	 */
	private final Set<decoratorsType> unresolvedDecorators = Collections
			.synchronizedSet(Collections.newSetFromMap(new IdentityHashMap<>()));

	private boolean ignoreBooleans;

	/**
	 * True iff this {@link Function} is decorated with tf.function.
	 */
	private Boolean hybrid;

	private Boolean recursive;

	/**
	 * True iff this {@link Function}'s body performs a (transitive) TensorFlow tensor computation. {@code null} when it could not be
	 * determined (e.g., no call-graph node), in which case the precondition does not block hybridization. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/709.
	 */
	private Boolean hasTensorComputation;

	/**
	 * True iff {@link #hasTensorComputation} is {@code false}, but the scan met a call it couldn't resolve that may compute tensors. The
	 * absence of a tensor computation is then not established, so the hybrid-to-eager benefit precondition (P6) does not de-hybridize the
	 * function. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/997.
	 */
	private boolean tensorComputationUnresolved;

	/**
	 * True iff this {@link Function}'s body (transitively) invokes an eager-only API (e.g. {@code Tensor.numpy()}), which raises under
	 * {@code tf.function} tracing. {@code null} when it could not be determined (e.g., no call-graph node), in which case the precondition
	 * does not block hybridization. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/363.
	 */
	private Boolean hasEagerOnlyCalls;

	/**
	 * True iff this hybrid {@link Function}'s body, or code it calls, calls an API that works only while a graph is being built
	 * ({@link GraphOnlyCallAnalysis}), so that removing its decorator breaks it. {@code null} when it could not be determined, in which
	 * case the precondition does not block. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1171.
	 */
	private Boolean hasGraphOnlyCalls;

	/**
	 * True iff this {@link Function}'s body (transitively) applies a numpy/scipy API to a value flowing from its parameters, which raises
	 * under {@code tf.function} tracing. {@code null} when it could not be determined (e.g., no call-graph node), in which case the
	 * precondition does not block hybridization. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/740.
	 */
	private Boolean hasNumpyCallsOnParameters;

	/**
	 * The shapes this {@link Function}'s body (transitively) passes to NumPy that are static in every analysis context, collected over its
	 * call-graph nodes as requirements on the input signature it is emitted with. A trace sees the signature's shapes rather than an
	 * argument's, so each read is static at trace time only if the emitted signature keeps it static
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1372). Empty when none is read or the reads were not computed.
	 */
	private Set<StaticShapeReadAnalysis.AxisRead> numpyStaticShapeReads = Set.of();

	/**
	 * True iff this {@link Function}'s body (transitively) applies Python to a tensor, as the tensor-type analysis types it, in a way
	 * tracing cannot carry: {@code bool} of it, or a branch on it whose paths disagree about {@code None}. {@code null} when undetermined.
	 * See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1074 and
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1083.
	 */
	private Boolean hasUntraceablePythonOnParameters;

	/**
	 * True iff this {@link Function}'s body passes a non-string constant where a TensorFlow API declares its {@code name} parameter (e.g.,
	 * {@code tf.sqrt(x, tf.float32)}), which raises under {@code tf.function} tracing. Unlike the call-graph-based safety checks above,
	 * this is computed by a syntactic scan of the body. {@code null} when it could not be determined (an AST traversal failure), in which
	 * case the precondition does not block hybridization. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/814.
	 */
	private Boolean hasInvalidNameArguments;

	/** Whether this function calls, directly or transitively, a function whose name argument raises under tracing (issue 1087). */
	private boolean callsInvalidNameArguments;

	/**
	 * The parameters, defaulting to {@code None}, that this function's body forwards as the name of an API whose own default name is a
	 * string, so that a call omitting one raises under tracing (issue 1087). Filled by {@link #computeInvalidNameArguments()}.
	 */
	private final Set<String> forwardedNoneNameParameters = new HashSet<>();

	/** Whether this function's body passes an invalid name argument that is not a forwarded {@code None}-defaulting parameter. */
	private boolean unconditionalInvalidNameArguments;

	/**
	 * True iff this {@link Function} has at least one parameter that is likely a primitive, other than a boolean when booleans are ignored,
	 * whose value may vary between calls: neither a defaulted parameter that no call supplies nor one bound to the same constant at every
	 * call. A parameter whose points-to set is empty doesn't count.
	 */
	private Boolean hasPrimitiveParameter;

	/**
	 * True iff one of the parameters that make {@link #hasPrimitiveParameter} true is established to vary: its points-to sets in its
	 * calling contexts together hold at least two distinct primitive constants in the same position, the parameter itself or an element of
	 * a list or a tuple it receives. A Python scalar of unknown value, the engine's one key per scalar type, establishes nothing. Only this
	 * fact lets {@link PreconditionSuccess#P3} remove a developer's decorator; a primitive that merely may vary still refuses a conversion
	 * ({@link PreconditionFailure#HAS_PRIMITIVE_PARAMETERS}).
	 */
	private Boolean hasEstablishedVaryingPrimitiveParameter;

	/**
	 * True iff this {@link Function} has at least one parameter that is a tf.Tensor (https://bit.ly/3vYG7iP).
	 */
	private Boolean hasTensorParameter;

	/**
	 * True iff {@link #hasTensorParameter} was set by {@link #inferTensorParameters}'s speculative context analysis rather than by any
	 * {@link Parameter}'s own classification. Speculation fires only when no parameter classified, so it leaves every {@link Parameter}'s
	 * {@link Parameter#isTensor()} at {@code FALSE} and its {@link Parameter#getTensorTypes()} empty; {@link #computeInputSignature()}
	 * reads this to report the honest blocking reason instead of dispatching per parameter and reporting each as non-tensor (#783).
	 */
	private boolean tensorParameterFromSpeculation;

	private PreconditionSuccess passingPrecondition;

	/**
	 * The refactoring that this {@link Function} qualifies for. There should be only one as the refactorings are mutually exclusive.
	 */
	private Refactoring refactoring;

	private RefactoringStatus status = new RefactoringStatus();

	private Set<Transformation> transformations = new HashSet<>();

	/**
	 * Positional parameters wrapped as {@link Parameter}s. Built once in the constructor; never re-assigned. Empty if the underlying Jython
	 * {@code args} array is null or has zero entries.
	 */
	private final List<Parameter> parameters;

	public Function(FunctionDefinition fd, boolean ignoreBooleans, boolean alwaysFollowTypeHints, boolean useSpeculativeAnalysis) {
		this(fd, ignoreBooleans, alwaysFollowTypeHints, useSpeculativeAnalysis, false);
	}

	public Function(FunctionDefinition fd, boolean ignoreBooleans, boolean alwaysFollowTypeHints, boolean useSpeculativeAnalysis,
			boolean inferInputSignatures) {
		this.functionDefinition = fd;
		this.ignoreBooleans = ignoreBooleans;
		this.alwaysFollowTypeHints = alwaysFollowTypeHints;
		this.useSpeculativeAnalysis = useSpeculativeAnalysis;
		this.inferInputSignatures = inferInputSignatures;

		// Jython's `argumentsType` is the whole parameter-list node; its `.args` field is the positional/positional-or-keyword name array.
		// `vararg`, `kwarg`, and `kwonlyargs` are sibling fields on the same node that we don't currently wrap.
		// Tracked at https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/465.
		argumentsType args = fd.getFunctionDef().args;
		List<Parameter> built = new ArrayList<>();
		if (args != null && args.args != null)
			for (int i = 0; i < args.args.length; i++)
				built.add(new Parameter(args, i, this));
		// Keyword-only parameters (declared after a bare `*`) are a sibling array; tensor parameters declared keyword-only (idiomatic in
		// Keras `call()` methods) would otherwise be missed (#607). `vararg`/`kwarg` remain unwrapped (#465).
		if (args != null && args.kwonlyargs != null)
			for (int i = 0; i < args.kwonlyargs.length; i++)
				built.add(new Parameter(args, i, this, true));
		this.parameters = Collections.unmodifiableList(built);

		// The rest-keyword slot is read off the declaration rather than wrapped, since what the signature reduction needs from it is only
		// whether it exists (#902). Wrapping it as a `Parameter` is #465.
		this.variableKeywordParameter = args != null && args.kwarg != null;
		this.variablePositionalParameter = args != null && args.vararg != null;
	}

	public void addFailure(PreconditionFailure failure, String message) {
		// If is side-effects is filled, we can't set a precondition failure that we can't determine them.
		assert this.getHasPythonSideEffects() == null
				|| failure != PreconditionFailure.UNDETERMINABLE_SIDE_EFFECTS : "Can't both have side-effects filled and have tem undterminable.";

		this.addStatus(RefactoringStatus.ERROR, message, failure.getCode());
	}

	public void addInfo(Information information, String message) {
		this.addInfo(message, information.getCode());
	}

	public void addInfo(String message) {
		this.addInfo(message, RefactoringStatusEntry.NO_CODE);
	}

	private void addInfo(String message, int code) {
		this.addStatus(RefactoringStatus.INFO, message, code);
	}

	private void addStatus(int status, String message, int code) {
		FunctionDef functionDef = this.getFunctionDefinition().getFunctionDef();

		// https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/369.
		// Adding a very simply context here; only highlights the function name.
		int offset = getOffset(this.getContainingDocument(), functionDef.name);
		int length = getFullRepresentationString(functionDef).length();

		IRegion region = new Region(offset, length);
		RefactoringStatusContext context = new FileStatusContext(this.getContainingActualFile(), region);

		this.getStatus().addEntry(status, message, context, PLUGIN_ID, code, this);
	}

	protected void addTransformation(Transformation transformation) {
		assert (transformation != CONVERT_TO_EAGER || !this.getTransformations().contains(CONVERT_TO_HYBRID))
				&& (transformation != CONVERT_TO_HYBRID
						|| !this.getTransformations().contains(CONVERT_TO_EAGER)) : "Conversion transformations are mutually exclusive.";

		this.transformations.add(transformation);
	}

	public void addWarning(String message) {
		this.addStatus(RefactoringStatus.WARNING, message, RefactoringStatusEntry.NO_CODE);
	}

	private void addWarning(Information information, String message) {
		this.addStatus(RefactoringStatus.WARNING, message, information.getCode());
	}

	/**
	 * Check refactoring preconditions. The status is added to this {@link Function}.
	 *
	 * @see #getStatus()
	 */
	public void check() {
		if (!this.isHybrid() && this.undeterminableDecorator != null) {
			// A decorator that may be tf.function, through an assignment that can't be followed (issue 1364). Converting the function to
			// hybrid would stack a second tf.function where the decorator is one.
			this.setRefactoring(CONVERT_EAGER_FUNCTION_TO_HYBRID);
			this.addFailure(PreconditionFailure.HAS_UNDETERMINABLE_DECORATOR,
					"Can't hybridize a function whose decorator `" + getFullRepresentationString(this.undeterminableDecorator.func)
							+ "` may be tf.function: an assignment binding its name can't be followed to what it binds.");
		} else if (!this.isHybrid()) { // Eager. Table 1.
			this.setRefactoring(CONVERT_EAGER_FUNCTION_TO_HYBRID);

			if (this.getHasTensorParameter() != null && this.getHasTensorParameter()) {
				this.addInfo("This eager function likely has a tensor parameter.");
				if (this.getHasPrimitiveParameter() != null && !this.getHasPrimitiveParameter()) {
					this.addInfo("This eager function likely does not have a primitive parameter.");
					if (this.getHasPythonSideEffects() != null && !this.getHasPythonSideEffects()) {
						this.addInfo("This eager function does not have Python side-effects.");
						if (this.isRecursive() != null && !this.isRecursive()) {
							this.addInfo("This eager function is not recursive.");

							if (this.getHasEagerOnlyCalls() != null && this.getHasEagerOnlyCalls())
								// Invokes an eager-only API, which raises under tf.function tracing (issue 363). A safety failure, so it
								// takes precedence over the barren benefit signal below.
								this.addFailure(PreconditionFailure.HAS_EAGER_ONLY_CALLS,
										"Can't hybridize a function that calls eager-only APIs like Tensor.numpy().");
							else if (this.getHasNumpyCallsOnParameters() != null && this.getHasNumpyCallsOnParameters())
								// Applies numpy to parameter-flowing values, which raises under tf.function tracing (issue 740). The
								// second safety failure in the family; also precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_NUMPY_CALLS_ON_PARAMETERS,
										"Can't hybridize a function that applies numpy to values derived from its parameters.");
							else if (this.appliesNumpyToShapesUnfixedBySignature())
								// Applies numpy to a shape that is static in every call, but that the signature it would be emitted with
								// leaves None at trace time, which numpy rejects (issue 1372). The same safety failure, read against the
								// emitted signature.
								this.addFailure(PreconditionFailure.HAS_NUMPY_CALLS_ON_PARAMETERS,
										"Can't hybridize a function that applies numpy to a tensor dimension its emitted input signature "
												+ "does not fix; the dimension may be None at trace time, which numpy rejects.");
							else if (this.getHasUntraceablePythonOnParameters() != null && this.getHasUntraceablePythonOnParameters())
								// Applies Python to a tensor in a way tracing cannot carry (issues 1074 and 1083). A safety failure
								// in the same family; also precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_UNTRACEABLE_PYTHON_ON_PARAMETERS,
										"Can't hybridize a function that applies bool to, or branches with paths disagreeing about None on, a tensor.");
							else if (this.getHasInvalidNameArguments() != null && this.getHasInvalidNameArguments()
									|| this.getCallsInvalidNameArguments())
								// Passes, or calls a function that passes, a name argument that only tracing validates and rejects
								// (issues 814 and 1087). The third safety failure in the family; also precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_INVALID_NAME_ARGUMENTS,
										"Can't hybridize a function that passes, or calls a function that passes, an invalid name argument to a TensorFlow API.");
							else if (this.getHasStaleVariableReads() != null && this.getHasStaleVariableReads())
								// Snapshots a model's variables before the model's first call, which raises under tracing when
								// optimizer slot creation lands on the lifting re-trace (issue 822). The fifth safety failure in the
								// family; also precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_STALE_VARIABLE_READS,
										"Can't hybridize a function that reads a model's variables before calling the model in its body; "
												+ "tracing would create optimizer state after the first trace.");
							else if (this.getHasTensorParameterIteration() != null && this.getHasTensorParameterIteration())
								// Iterates a parameter-derived tensor, which raises under tracing once the parameter is symbolic
								// (issue 830). The sixth safety failure in the family; also precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_TENSOR_PARAMETER_ITERATION,
										"Can't hybridize a function that iterates one of its tensor arguments with a Python loop; "
												+ "tracing makes the argument symbolic, which cannot be iterated.");
							else if (this.getHasTensorParameterItemAssignment() != null && this.getHasTensorParameterItemAssignment())
								// Stores into a parameter-derived tensor by subscript, which a symbolic tensor does not support (issue
								// 1098). A safety failure in the same family; also precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_TENSOR_PARAMETER_ITEM_ASSIGNMENT,
										"Can't hybridize a function that assigns into one of its tensor arguments by index; "
												+ "tracing makes the argument symbolic, which does not support item assignment.");
							else if (this.getHasTensorParameterConstant() != null && this.getHasTensorParameterConstant())
								// Passes a parameter-derived tensor to tf.constant, which rejects a symbolic tensor (issue 1169). A safety
								// failure in the same family; also precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_TENSOR_PARAMETER_CONSTANT,
										"Can't hybridize a function that passes one of its tensor arguments to tf.constant; "
												+ "tracing makes the argument symbolic, which tf.constant rejects.");
							else if (TRUE.equals(this.getReadsListAppendedInTensorLoop()))
								// Appends to a Python list in a loop AutoGraph stages as a tf.while_loop and reads the list after the loop,
								// which reaches into the loop's graph (issue 1350). A safety failure in the same family; also precedes the
								// benefit signal.
								this.addFailure(PreconditionFailure.READS_LIST_APPENDED_IN_TENSOR_LOOP,
										"Can't hybridize a function that appends to a Python list in a loop over a tensor and reads the list "
												+ "after the loop; tracing stages the loop as a tf.while_loop, whose tensors can't be read "
												+ "outside it.");
							else if (this.getHasConflictingEagerDtypeCoercions() != null && this.getHasConflictingEagerDtypeCoercions())
								// A parameter's direct consumers impose different eager-effective dtypes (issue 861, Case 1): eager
								// execution coerces the argument differently at each op, so no single input signature preserves
								// semantics and a bare decorator raises at the first mismatched op. The seventh safety failure in the
								// family; also precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_CONFLICTING_EAGER_DTYPE_COERCIONS,
										"Can't hybridize a function whose parameter combines with tensors of different dtypes; "
												+ "eager execution coerces the argument per operation, so no single input signature "
												+ "preserves its semantics.");
							else if (TRUE.equals(this.getHasNumpyElementDtypeCoercions()))
								// An element of a NumPy argument is combined with a value of another dtype (issue 1111): eagerly the
								// element is a NumPy scalar the operation converts, but traced the argument is a tensor of its own dtype,
								// whose element the operation rejects. A safety failure; it precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_NUMPY_ELEMENT_DTYPE_COERCIONS,
										"Can't hybridize a function that combines an element of a NumPy argument with a tensor of another "
												+ "dtype; eager execution converts the element, but tracing makes the argument a tensor of "
												+ "its own dtype, which the operation rejects.");
							else if (TRUE.equals(this.getReturnsNumpyArray()))
								// A caller receives a NumPy array from the function today (issue 1199): traced, the array argument is a
								// tensor, so the function returns a tensor, and a caller using it as an array breaks. A safety failure;
								// it precedes the benefit signal.
								this.addFailure(PreconditionFailure.RETURNS_NUMPY_ARRAY,
										"Can't hybridize a function that returns a NumPy array to a caller; tracing makes the array argument "
												+ "a tensor, so the caller would receive a tensor instead.");
							else if (this.requiresUnwritableEagerDtypePin())
								// A parameter is fed a dtype its consumers do not impose, and no specification will be written to
								// reproduce the conversion at the trace boundary. Eagerly the argument converts at the operation; under
								// tracing it materializes at the dtype it was fed and the operation raises (#861, Case 1). Unlike the
								// conflicting case above, a specification WOULD preserve this function exactly, naming the imposed dtype;
								// what is missing is the specification, not the answer.
								this.addFailure(PreconditionFailure.HAS_UNWRITABLE_EAGER_DTYPE_PIN,
										"Can't hybridize a function whose parameter is fed a dtype its consumers do not impose unless an "
												+ "input signature is written: eager execution converts the argument at the operation, and "
												+ "tracing without a signature carries the fed dtype in instead.");
							else if (this.getHasKerasSymbolicArguments() != null && this.getHasKerasSymbolicArguments())
								// A call site passes a Keras symbolic tensor (issue 887): tf.function is one of the APIs a KerasTensor
								// refuses, so the decorator raises on the first call before anything is traced, bare or with a
								// signature. The eighth safety failure in the family; also precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_KERAS_SYMBOLIC_ARGUMENTS,
										"Can't hybridize a function called with a Keras symbolic tensor; tf.function refuses a "
												+ "KerasTensor, so the decorator raises before anything is traced.");
							else if (this.getHasUncrossableBoundaryValues() != null && this.getHasUncrossableBoundaryValues())
								// A returned variable or tensor array is converted to a tensor at the tf.function boundary, losing its
								// identity and mutability, and a passed tensor spec or set makes the call raise (issues 1075 and 1184). A
								// safety failure; it precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_UNCROSSABLE_BOUNDARY_VALUES,
										"Can't hybridize a function that returns a tf.Variable or tf.TensorArray, which tf.function "
												+ "converts to a tensor, or is passed a tf.TensorSpec or a set, which makes the call raise.");
							else if (this.getHasReboundStateReads() != null && this.getHasReboundStateReads())
								// Reads a tensor or a Python scalar from a field another function rebinds between calls, so a trace
								// keeps the value the field held when it was traced (issues 1076 and 1048). A safety failure; it
								// precedes the benefit signal.
								this.addFailure(PreconditionFailure.HAS_REBOUND_STATE_READS,
										"Can't hybridize a function that reads a tensor or a Python scalar from a field another function "
												+ "rebinds; a trace would keep the value the field held when it was traced. It reads the "
												+ this.reboundStateWrite + ".");
							else if (TRUE.equals(this.getReturnsPrimitive()) && !FALSE.equals(this.getHasUsedResults()))
								// A returned Python primitive, at the top level or inside a returned container, is converted to a
								// tensor at the tf.function boundary, so the caller no longer receives a Python value (issue 1117). A
								// function whose every call discards its result has no caller the change can reach; ignorance of the
								// callers still refuses. A safety failure; it precedes the benefit signal.
								this.addFailure(PreconditionFailure.RETURNS_PYTHON_PRIMITIVE,
										"Can't hybridize a function that may return a Python int, float, str, or bool, which tf.function "
												+ "converts to a tensor.");
							else if (TRUE.equals(this.getReturnsTensorShape()))
								// A returned tf.TensorShape, at the top level or inside a returned container, makes tracing raise when an
								// extent is unknown, and is otherwise converted to a tensor at the tf.function boundary (issue 1293). The
								// first happens whatever the callers do with the result, so a discarded result refuses too. A safety
								// failure; it precedes the benefit signal.
								this.addFailure(PreconditionFailure.RETURNS_TENSOR_SHAPE,
										"Can't hybridize a function that may return a tf.TensorShape, which tf.function rejects when an "
												+ "extent is unknown and otherwise converts to a tensor.");
							else if (TRUE.equals(this.getPassesShapeValueAcrossBoundary()))
								// A shape known only as a tensor value crosses the boundary, inbound into a returned op's shape operand or
								// outbound from a dynamic shape op: tracing keeps the shape tensor's type but not its value, so a caller's
								// static dimensions become None. Conservative: no downstream static read is proven. A safety failure; it
								// precedes the benefit signal. Converting a hybrid function's decorator cannot introduce it, since its
								// boundary already exists, so the hybrid side does not check it.
								this.addFailure(PreconditionFailure.PASSES_SHAPE_VALUE_ACROSS_BOUNDARY,
										"Can't hybridize a function that passes a tensor shape's value across its boundary; tracing keeps the "
												+ "shape tensor's type but not its value, so a caller's static shape is lost.");
							else if (this.isBoundCustomGradientMethod())
								// A `tf.custom_gradient` method with a bound first argument fails under tf.function in either decorator
								// order (issue 1000): above it, graph-mode custom_gradient converts `self` or `cls` to a tensor; beneath
								// it, the gradient function's return is rejected. A safety failure; it precedes the benefit signal.
								this.addFailure(PreconditionFailure.IS_BOUND_CUSTOM_GRADIENT_METHOD,
										"Can't hybridize a tf.custom_gradient method with a bound self or cls argument; tf.function "
												+ "fails with it in either decorator order.");
							else if (TRUE.equals(this.getReshapesWithScalarShape()))
								// Reshapes with a shape operand that may be rank 0, which the eager kernel accepts and
								// graph shape inference rejects (issue 1170). A safety failure; it precedes the benefit
								// signal.
								this.addFailure(PreconditionFailure.RESHAPES_WITH_SCALAR_SHAPE,
										"Can't hybridize a function that calls tf.reshape with a scalar shape, such as -1; tracing requires "
												+ "a rank-1 shape.");
							else if (TRUE.equals(this.getMayBuildLayers()) && !TRUE.equals(this.getReceiverIsModel())
									&& this.getLayerBuildShape() != null)
								// Builds a Keras layer in a shape that changes behavior under tf.function: it constructs one in its
								// trace, may first call one on a retrace, or reaches sublayers whose names may collide once the
								// enclosing scopes are dropped, in a run that may save or load weights by name (issues 1172 and 1224).
								// A model's call saves regardless, so it is exempt; a method whose receiver is unknown is checked. A
								// function that is no method is checked for the first two shapes (issue 1122); it runs inside no
								// layer's scope, so it has no names to collide. A safety failure; it precedes the benefit signal.
								this.addFailure(PreconditionFailure.MAY_BUILD_LAYERS, "Can't hybridize a function that "
										+ this.getLayerBuildShape().getReason() + ": " + this.layerBuildDetail + ".");
							else if (this.tracingChangesGuardedException().isPresent() || this.bodyHandlerChange.isPresent())
								// A guard around a call dispatches on its exception, but the argument may fail a static check, which a
								// bare decorator raises at trace time as another exception than the kernel's (issue 1014). The decorator
								// itself changes the exception, so no signature can be withheld to preserve the dispatch. A safety
								// failure; it precedes the benefit signal.
								this.addFailure(PreconditionFailure.TRACING_CHANGES_GUARDED_EXCEPTION, this.tracingChangesGuardedException()
										.map(exceptions -> "Can't hybridize a function called inside an assertRaises, pytest.raises, or try "
												+ "statement with an argument whose shape or dtype no unguarded call is known to pass; tracing "
												+ "it may raise " + exceptions
												+ " in place of the TensorFlow error, which the guard treats differently.")
										.orElseGet(() -> "Can't hybridize a function whose body calls TensorFlow inside a try statement "
												+ "that dispatches on " + this.bodyHandlerChange.get() + "."));
							else if (this.getHasTensorComputation() != null && !this.getHasTensorComputation())
								// Performs no tensor computation, so hybridization is unlikely to help (issue 709). Leaving it eager is
								// incompleteness-safe: it never violates semantics preservation.
								this.addFailure(PreconditionFailure.NO_TENSOR_COMPUTATION,
										"This function performs no tensor computation, so hybridization is unlikely to improve performance.");
							else if (TRUE.equals(this.getCallerCovered()))
								// Blocking as of issue 826, promoted from the phase-1 advisory (issue 767) on corpus evidence: a
								// covered function's computation is already traced on every executed path, so conversion adds only a
								// redundant nested trace boundary. Allow-on-unknown: only a determinate TRUE blocks.
								this.addFailure(PreconditionFailure.HAS_COVERED_CALLERS,
										"Every known call path to this function comes from hybridized code, so its computation "
												+ "is already traced; hybridizing it would add no benefit.");
							else if (this.returnsOperation())
								// Issue 929: the tracer accepts only Tensors, ExtensionTypes, or None as a return. A function returning
								// an Operation therefore raises under any decorator, with or without a signature, so the conversion is
								// declined rather than its specification withheld: there is no decoration of it that works.
								this.addFailure(PreconditionFailure.RETURNS_OPERATION,
										"Can't hybridize a function returning a tf.Operation: tf.function accepts only Tensors, "
												+ "ExtensionTypes, or None as a return value, so the decorator raises regardless of "
												+ "any input signature.");
							else {
								this.addTransformation(Transformation.CONVERT_TO_HYBRID);
								this.setPassingPrecondition(P1);

								/*
								 * The eager→hybrid conversion emits the inferred signature into the new decorator during the change
								 * (`convertToHybrid`). Compute it here too so the inferred signature is observable at analysis time
								 * (wizard, evaluator), mirroring how the reconfigure path computes it while checking preconditions. The
								 * result is memoized, so the change does not recompute it, and computing it has no bearing on the P1
								 * decision.
								 */
								if (this.getInferInputSignatures()) {
									this.inferInputSignature();

									// The third disposition of issue 864: the signature leaves unresolved an axis the body reads
									// statically (issue 811), so emitting it would break the function at trace time, while the bare
									// decorator is exactly what the tool ships with inference off and works there. Withhold the
									// signature, keep the conversion, and surface the withholding as the function-level absence so a
									// reader can tell "hybridized without a signature because one could not be written safely" from
									// both "hybridized with a signature" and "not hybridized". The reconfiguration path keeps
									// declining with the precondition failure: there the decoration already exists, and changing its
									// argument is the only action on the table.
									// Issue 928: the function is reached through `tf.distribute.Strategy.run`, which does not preserve
									// the declared argument structure. A signature accurate for a direct call therefore describes a
									// calling convention this function will not be called by, and it raises on arity before any
									// argument is examined. The bare decorator is what runs on that path, so withhold the signature
									// and keep the conversion, exactly as for the statically-read-axis case below.
									// The decision is `conversionWithholdsSignature`'s, which the numpy check above reads too (issue 1372).
									if (this.getInferredInputSignature().isPresent())
										this.conversionWithholdsSignature().ifPresent(reason -> {
											this.inferredInputSignature = new InferenceResult.Absent(reason);
											this.addInfo(INPUT_SIGNATURE_INFERENCE, reason == AbsenceReason.WITHHELD_REPLICA_INVOKED ? "`"
													+ this + "` is invoked through a distribution strategy, which does not preserve its "
													+ "declared argument structure, so the signature is withheld and the function is "
													+ "hybridized with a bare decorator instead."
													: "The inferred input signature of `" + this
															+ "` leaves unspecified a tensor dimension "
															+ "its body reads statically, so the signature is withheld and the function is "
															+ "hybridized with a bare decorator instead.");
										});
								}
							}
						} else if (this.isRecursive() != null) // it's recursive.
							this.addFailure(PreconditionFailure.IS_RECURSIVE, "Can't hybridize a recursive function.");
					} else if (this.getHasPythonSideEffects() != null) { // it has side-effects.
						this.addFailure(PreconditionFailure.HAS_PYTHON_SIDE_EFFECTS,
								"Can't hybridize a function with Python side-effects.");

						if (this.isRecursive() != null && this.isRecursive())
							this.addFailure(PreconditionFailure.IS_RECURSIVE, "Can't hybridize a recursive function.");
					}
				} else if (this.getHasPrimitiveParameter() != null) { // it has primitive parameters.
					this.addFailure(HAS_PRIMITIVE_PARAMETERS, "Hybridizing a function with primitive parameters may induce retracing.");

					if (this.getHasPythonSideEffects() != null && this.getHasPythonSideEffects())
						this.addFailure(PreconditionFailure.HAS_PYTHON_SIDE_EFFECTS,
								"Can't hybridize a function with Python side-effects.");

					if (this.isRecursive() != null && this.isRecursive())
						this.addFailure(PreconditionFailure.IS_RECURSIVE, "Can't hybridize a recursive function.");
				}
			} else if (this.getHasTensorParameter() != null) { // no tensor parameters.
				this.addFailure(PreconditionFailure.HAS_NO_TENSOR_PARAMETERS,
						"This function has no tensor parameters and may not benefit from hybridization.");

				if (this.getHasPrimitiveParameter() != null && this.getHasPrimitiveParameter())
					this.addFailure(HAS_PRIMITIVE_PARAMETERS, "Hybridizing a function with primitive parameters may induce retracing.");

				if (this.getHasPythonSideEffects() != null && this.getHasPythonSideEffects())
					this.addFailure(PreconditionFailure.HAS_PYTHON_SIDE_EFFECTS, "Can't hybridize a function with Python side-effects.");

				if (this.isRecursive() != null && this.isRecursive())
					this.addFailure(PreconditionFailure.IS_RECURSIVE, "Can't hybridize a recursive function.");
			}
		} else if (this.isConditionallyHybrid()) {
			// The decorator may be tf.function or something else, by which of its name's bindings runs (issue 1364). Adding a tf.function
			// would stack a second one where the decorator is tf.function, and removing or reconfiguring the decorator would change, or
			// break, what it does where it is something else. So no refactoring is offered.
			this.setRefactoring(OPTIMIZE_HYBRID_FUNCTION);
			this.addFailure(PreconditionFailure.IS_CONDITIONALLY_HYBRID,
					"Can't refactor a function whose decorator may be tf.function or something else, by which of its name's bindings runs.");
		} else { // Hybrid. Use table 2.
			this.setRefactoring(OPTIMIZE_HYBRID_FUNCTION);

			if (TRUE.equals(this.getCallerCovered()))
				// Advisory only, the measurement phase for de-hybridizing covered hybrid functions (issue 827), mirroring the
				// staging the conversion side went through before its blocking promotion (issue 826): a covered hybrid function's
				// decorator is redundant on every executed path, but removing it deletes an enforced boundary (any supplied
				// input_signature validation) and leans on the dead-caller semantics, so the transformation waits on corpus
				// evidence gathered through this INFO and the caller-covered column.
				this.addInfo(Information.CALLER_COVERAGE,
						"Every known call path to this hybrid function comes from hybridized code, so its decorator is redundant "
								+ "on every executed path; de-hybridizing it may be beneficial.");

			// A supplied `input_signature` keeps the function hybrid where a hybrid-to-eager rule below would otherwise remove it (issue
			// 997): the rule still runs, side-effect and recursion checks included, but its CONVERT_TO_EAGER decision is replaced by a
			// HAS_SUPPLIED_INPUT_SIGNATURE failure. See `convertToEagerUnlessSignatureSupplied`.

			// A "no tensor parameter" verdict is an established absence only if every parameter's classification is a determination. One
			// with no abstract value (an argument produced by an op the analysis doesn't model, such as `"_%d" % i` or `d.get(k)`, or lost
			// through `wrapper(*args, **kwargs)`) concluded nothing, so the function is kept hybrid and reported as having tensor
			// parameters that can't be inferred (issue 997).
			if (FALSE.equals(this.getHasTensorParameter()) && !this.isTensorParameterAbsenceEstablished()
					&& !this.getHybridizationParameters().hasInputSignatureParam())
				this.addFailure(PreconditionFailure.UNDETERMINABLE_TENSOR_PARAMETER,
						"Can't infer tensor parameters for this hybrid function: a parameter has no abstract value, so it is kept hybrid.");
			else if (FALSE.equals(this.getHasTensorParameter())) {
				this.addInfo("This hybrid function does not likely have a tensor parameter from tensor analysis.");

				if (this.getHasPythonSideEffects() != null && !this.getHasPythonSideEffects()) {
					this.addInfo("This hybrid function does not have Python side-effects.");
					this.convertToEagerUnlessSignatureSupplied(P2);
				} else if (this.getHasPythonSideEffects() != null) // it has side-effects.
					this.addFailure(PreconditionFailure.HAS_PYTHON_SIDE_EFFECTS,
							"De-hybridizing a function with Python side-effects may alter semantics.");
			} else if (this.getHasTensorParameter() != null) { // it has a tensor parameter.
				this.addInfo("This hybrid function likely has a tensor parameter.");
				// A primitive parameter removes the developer's decorator only when it is established to vary.
				if (TRUE.equals(this.getHasPrimitiveParameter()) && TRUE.equals(this.getHasEstablishedVaryingPrimitiveParameter())) {
					this.addInfo("This hybrid function likely has a primitive parameter.");
					// if it does not have side-effects.
					if (this.getHasPythonSideEffects() != null && !this.getHasPythonSideEffects()) {
						this.addInfo("This hybrid function does not have Python side-effects.");
						this.convertToEagerUnlessSignatureSupplied(P3);
					} else if (this.getHasPythonSideEffects() != null) // it has side-effects.
						this.addFailure(HAS_PYTHON_SIDE_EFFECTS, "De-hybridizing a function with Python side-effects may alter semantics.");
				} else if (TRUE.equals(this.getHasPrimitiveParameter())) {
					// A primitive that may vary but isn't established to, such as one int of unknown value, keeps the developer's
					// decorator: removing it is a change the analysis can't justify. Nor is the function reconfigured, since a signature
					// would turn the primitive into a tensor.
					this.addInfo(
							"This hybrid function has a primitive parameter that may vary, but no two distinct values of it are known.");

					if (this.getHybridizationParameters().hasInputSignatureParam())
						this.addFailure(PreconditionFailure.HAS_SUPPLIED_INPUT_SIGNATURE, getSuppliedInputSignatureMessage(P3));
					else
						this.addFailure(PreconditionFailure.PRIMITIVE_PARAMETER_NOT_ESTABLISHED_TO_VARY,
								"This hybrid function's primitive parameter isn't known to take two distinct values, so it is kept hybrid.");
				} else if (this.getHasPrimitiveParameter() != null) { // no primitive parameter.
					if (this.getHasTensorComputation() != null && !this.getHasTensorComputation() && this.isTensorComputationUnresolved())
						// Not established as barren: a call the analysis could not resolve may compute tensors, and de-hybridizing a
						// function that does (and possibly relies on graph mode, such as `optimizer.get_gradients`) breaks it (issue 997).
						// Keep the developer's decorator.
						this.addInfo(
								"This hybrid function performs no tensor computation the analysis can see, but it has an unresolved call, so it is kept hybrid.");

					if (this.getHasTensorComputation() != null && !this.getHasTensorComputation()
							&& !this.isTensorComputationUnresolved()) {
						// Barren (issue 709): a hybrid function performing no tensor computation gains nothing from graph execution, only
						// tracing overhead, so de-hybridize it when semantics are preserved (no Python side-effects). This is the
						// hybrid-to-eager counterpart of the eager-to-hybrid NO_TENSOR_COMPUTATION precondition and a peer of P2/P3.
						this.addInfo("This hybrid function performs no tensor computation.");

						if (this.getHasPythonSideEffects() != null && !this.getHasPythonSideEffects()) {
							this.addInfo("This hybrid function does not have Python side-effects.");
							this.convertToEagerUnlessSignatureSupplied(P6);
						} else if (this.getHasPythonSideEffects() != null) // it has side-effects.
							this.addFailure(HAS_PYTHON_SIDE_EFFECTS,
									"De-hybridizing a function with Python side-effects may alter semantics.");
					} else {
						/*
						 * This function is already correctly hybrid (tensor parameter, no primitive parameter). When input-signature
						 * inference is enabled, the function is side-effect-free and non-recursive, and a signature can be inferred and
						 * emitted, the decorator is reconfigured: if it carries no `input_signature` yet, add the inferred one (the add
						 * path); if it carries one broader than the inferred one, narrow it unless a precondition declines (issue 808); if
						 * it carries one more specific than, or incomparable with, the inferred one, report the disagreement and leave it
						 * unchanged; if they agree, do nothing. A supplied signature whose content could not be modeled is left untouched.
						 * Gating on the flag keeps the default precondition matrix unchanged.
						 */
						// A signature the developer already supplied has already disabled a rest-keyword slot, so a caller passing a
						// keyword raises today, before this refactoring touches anything. Nothing here can repair that, and rewriting
						// the signature would not: the report is the action. Warned rather than failed, since the function's
						// hybridization is not what is wrong with it, and gated on inference like every other signature diagnostic
						// (#902). Only a slot some keyword may reach is a problem: a caller passing none is unaffected (#1397).
						if (this.getInferInputSignatures() && this.mayReceiveVariableKeywordArgument()
								&& this.getHybridizationParameters().hasInputSignatureParam())
							this.addWarning("This hybrid function declares a `**kwargs` parameter alongside an input signature. The "
									+ "signature fixes the arguments the function accepts, so that parameter absorbs nothing and any "
									+ "caller passing a keyword argument raises; for a Keras layer that caller is Keras itself, which "
									+ "passes `training`. Removing the input signature, or the `**kwargs` parameter, resolves it.");

						// An unresolved statically-read axis blocks every reconfigure path: writing the inferred signature (adding or
						// overwriting) would break the function at trace time (issue 811).
						boolean unresolvedStaticallyReadAxes = this.getHasUnresolvedStaticallyReadAxes() != null
								&& this.getHasUnresolvedStaticallyReadAxes();

						// A bound `tf.custom_gradient` method already fails under its `tf.function` in either decorator order (issue
						// 1000), so a signature written into that decorator would change nothing that runs; it is reported, not edited.
						boolean boundCustomGradient = this.getInferInputSignatures() && this.isBoundCustomGradientMethod();

						// A function reached through `tf.distribute.Strategy.run` raises on arity under any signature in its decorator,
						// since that path calls a clone of the function, decorator arguments included, with its arguments and keyword
						// arguments as two values (issue 928). The conversion path withholds the signature and keeps a bare decorator;
						// here the decorator already exists, so writing the signature is the only change, and it is reported instead.
						boolean replicaInvoked = this.getInferInputSignatures() && TRUE.equals(this.getReplicaInvoked());

						// The reconfiguration gates minus the axis check, so the blocked case below can tell "the axis was the sole
						// blocker" (code 18 reports alone) from "reconfiguration was never otherwise viable" (the pre-inference
						// terminal applies); see issue 865.
						boolean reconfigureOtherwiseViable = this.isReconfigurationOtherwiseViable();

						boolean canReconfigure = reconfigureOtherwiseViable && !unresolvedStaticallyReadAxes;

						if (canReconfigure && !this.getHybridizationParameters().hasInputSignatureParam()) {
							// Add path: no existing `input_signature`.
							this.narrateReconfigurationConditions();
							this.addTransformation(RECONFIGURE);
							this.setPassingPrecondition(P4);
						} else if (canReconfigure && this.getHybridizationParameters().getSuppliedInputSignature().isPresent()
								&& this.inferInputSignature() instanceof InferenceResult.Inferred(InputSignature inferred)) {
							// Adjudication path: an existing, fully-modeled `input_signature` is present, and it is compared against the
							// inferred one (issue 808). Under the closed-world assumption the reachable call sites are all the callers,
							// and the inferred signature is their join. A broader supplied signature is therefore narrowed: every caller
							// already conforms to the inferred one. A tighter or incomparable one means some reachable call already
							// violates it, so rewriting it would repair the program rather than refactor it; that is a failing
							// precondition, reported per parameter. `canReconfigure` implies inference succeeded (it gates on
							// `canEmitInferredInputSignature`), so the pattern always binds here.
							InputSignature supplied = this.getHybridizationParameters().getSuppliedInputSignature().get();

							switch (supplied.relate(inferred)) {
							case SUPPLIED_BROADER -> this.adjudicateBroaderSuppliedSignature(supplied, inferred);
							case SUPPLIED_TIGHTER, INCOMPARABLE -> this.reportSuppliedSignatureDisagreement(supplied, inferred);
							case AGREEMENT ->
									// No transformation applies, so the already-optimal verdict reports (issue 865's model: a function the
									// refactoring cannot further improve "fails" it, benignly).
									this.addFailure(PreconditionFailure.HAS_NO_PRIMITIVE_PARAMETERS,
											"Functions with no Python literal arguments may benefit from hybridization.");
							}
						} else if (reconfigureOtherwiseViable && unresolvedStaticallyReadAxes) {
							// The one emission issue 865 removes: this function is NOT already optimal, since a signature
							// improvement existed and was withheld as unwritable, so the already-optimal verdict would be false
							// here. The unresolved axis is the operative failure and reports alone (issue 811).
							// This branch is reached whether or not a signature is supplied: `canReconfigure` is false whenever the axis
							// is unresolved, so neither the add path nor the adjudication path above can have run. A single sentence
							// naming an `input_signature` would therefore name one the function may not have, which reads as though an
							// existing signature were being preserved (issue 953). Describe the effect on the program instead of the
							// transformation's name, which is `RECONFIGURE` in both cases because it acts on the decorator.
							this.addFailure(PreconditionFailure.HAS_UNRESOLVED_STATICALLY_READ_AXES,
									(this.getHybridizationParameters().hasInputSignatureParam()
											? "Can't reconfigure this function's input signature: "
											: "Can't add an input signature to this function: ")
											+ "its body reads a tensor dimension the inferred signature leaves unspecified.");
						} else {
							if (boundCustomGradient)
								// Not already optimal: the function's own decorator fails on every call, so the already-optimal verdict
								// would be false here. The bound method is the operative failure and reports instead (issue 1000).
								this.addFailure(PreconditionFailure.IS_BOUND_CUSTOM_GRADIENT_METHOD,
										"This hybrid tf.custom_gradient method has a bound self or cls argument, which tf.function "
												+ "fails with in either decorator order, so its decorator is not reconfigured.");
							else if (replicaInvoked)
								// Not already optimal: a signature may have been inferred, and it is the distribution strategy's call
								// path, not the function, that makes it unwritable (issue 928).
								this.addFailure(PreconditionFailure.IS_REPLICA_INVOKED,
										"This hybrid function is invoked through a distribution strategy, which does not preserve its "
												+ "declared argument structure, so no input signature is added to its decorator.");
							else if (this.getInferInputSignatures() && this.getHasPythonSideEffects() != null
									&& !this.getHasPythonSideEffects() && this.isRecursive() != null && !this.isRecursive()
									&& !this.canEmitInferredInputSignature() && this.inferInputSignature().signature().isPresent())
								// Not already optimal either: a signature was inferred but is withheld as unwritable, since its names
								// aren't in scope under the file's import shape (issue 1018).
								this.addFailure(PreconditionFailure.INFERRED_INPUT_SIGNATURE_NAMES_NOT_IMPORTED,
										"This hybrid function's inferred input signature uses TensorFlow names its file doesn't import, so its "
												+ "decorator is not reconfigured.");
							else
								// The pre-inference terminal, unchanged: no signature flow resolved anything here, so the already-optimal
								// verdict reports as it always did.
								this.addFailure(PreconditionFailure.HAS_NO_PRIMITIVE_PARAMETERS,
										"Functions with no Python literal arguments may benefit from hybridization.");

							if (this.getHasPythonSideEffects() != null && this.getHasPythonSideEffects())
								this.addFailure(PreconditionFailure.HAS_PYTHON_SIDE_EFFECTS,
										"De-hybridizing a function with Python side-effects may alter semantics.");
						}
					}
				}

				// Here, we have a hybrid function with a tensor parameter.
				if (this.isRecursive() != null && this.isRecursive()) // if it's recursive.
					// issue a warning.
					this.addWarning("Recursive tf.functions are not supported by TensorFlow.");
			}

			// Warn if the function has side-effects.
			if (this.getHasPythonSideEffects() != null && this.getHasPythonSideEffects())
				this.addWarning("This hybrid function potentially contains Python side-effects.");
		}
	}

	/**
	 * Discovers if this {@link Function} is hybrid. If so, populates this {@link Function}'s {@link HybridizationParameters}.
	 *
	 * @param monitor Progress monitor signaled while computing hybridization.
	 */
	public void computeHybridization(IProgressMonitor monitor) {
		// TODO: Consider mechanisms other than decorators (e.g., higher order functions; #3).
		monitor.beginTask("Computing hybridization ...", IProgressMonitor.UNKNOWN);

		// Reset cached state so a re-computation on the same instance starts clean. Without this, a previous hybrid
		// hit could leak past a subsequent run with no (or no hybrid) decorators and leave the function incorrectly
		// marked hybrid with stale `hybridizationParameters`. Function lifetime is currently per-refactoring-invocation
		// so re-computation isn't reachable today, but the reset is cheap and removes a reasoning hazard.
		this.hybridDecorator = null;
		this.conditionallyHybrid = false;
		this.undeterminableDecorator = null;
		this.hybridizationParameters = null;

		FunctionDefinition functionDefinition = this.getFunctionDefinition();
		decoratorsType[] decoratorArray = functionDefinition.getFunctionDef().decs;

		if (decoratorArray != null) {
			String containingModuleName = this.getContainingModuleName();
			File containingFile = this.getContainingFile();
			String containingFileName = containingFile.getName();
			IPythonNature nature = this.getNature();
			IProject project = this.getProject();

			// Iterate every decorator and remember the hybrid one (#118). The previous early-return-on-first
			// behaviour was correct for "is this function hybrid?" but forced HybridizationParameters to re-iterate
			// the decorators to recover the parameter source, running the expensive `isHybrid` probe a second time.
			// Now we run it once here, cache the hit, and let HybridizationParameters consume the cache. If a function
			// carries multiple hybrid decorators (unusual; stacking `@tf.function` is not semantically valid), the
			// last one in source order wins, matching legacy behaviour.
			for (decoratorsType decorator : decoratorArray) {
				String decoratorFunctionRepresentation = NodeUtils.getFullRepresentationString(decorator.func);
				LOG.info("Computing whether decorator: " + decoratorFunctionRepresentation + " is hybrid.");

				IDocument document = this.getContainingDocument();
				PySelection selection = null;

				// if this function is decorated with "tf.function."
				Hybridity hybridity = Hybridity.NOT_HYBRID;

				try {
					selection = Util.getSelection(decorator, document);
					hybridity = getHybridity(decorator, containingModuleName, containingFile, selection, nature, monitor);
				} catch (AmbiguousDeclaringModuleException | BadLocationException | NoDeclaringModuleException
						| NoTextSelectionException e) {
					String selectedText = null;
					try {
						selectedText = selection == null ? "(can't compute)" : selection.getSelectedText();
					} catch (BadLocationException e1) {
						// NOTE: No need to process; only for an error message.
						LOG.info("Can't get selected text.", e1);
					}

					if (Util.isGenerated(decorator))
						// Since tf.function isn't generated, skip generated decorators.
						LOG.info(String.format(
								"Encountered potentially generated decorator: %s in selection: %s, module: %s, file: %s, and project; %s.",
								decoratorFunctionRepresentation, selectedText, containingModuleName, containingFileName, project));
					else if (Util.isBuiltIn(decorator))
						// Since tf.function isn't built-in, skip built-in decorators.
						LOG.info(String.format(
								"Encountered potentially built-in decorator: %s in selection: %s, module: %s, file: %s, and project; %s.",
								decoratorFunctionRepresentation, selectedText, containingModuleName, containingFileName, project));
					else
						LOG.warn(String.format(
								"Can't determine if decorator: %s in selection: %s, module: %s, file: %s, and project; %s is hybrid.",
								decoratorFunctionRepresentation, selectedText, containingModuleName, containingFileName,
								nature.getProject()), e);

					this.addUnresolvedDecorator(decorator, e);
				}

				if (hybridity == Hybridity.UNDETERMINABLE)
					this.undeterminableDecorator = decorator;
				else if (hybridity != Hybridity.NOT_HYBRID) {
					this.hybridDecorator = decorator;
					this.conditionallyHybrid = hybridity == Hybridity.CONDITIONALLY_HYBRID;
				}
				monitor.worked(1);
			}
		}

		if (this.hybridDecorator != null) {
			this.setHybrid(TRUE);
			LOG.info(this + " is hybrid.");

			// Compute the hybridization parameters since we know now that this function is hybrid.
			LOG.info("Computing hybridization parameters.");
			this.hybridizationParameters = new HybridizationParameters();
			this.hybridizationParameters.computeParameters();
		} else {
			this.setHybrid(FALSE);
			LOG.info(this + " is not hybrid.");
		}
		monitor.done();
	}

	public void computeRecursion(CallGraph callGraph) throws CantComputeRecursionException, CoreException {
		// Get the nodes representing this function.
		Set<CGNode> nodes = this.getNodes(callGraph);

		if (nodes.isEmpty())
			throw new CantComputeRecursionException("Can't compute if " + this + " is recusive without a call graph node.");

		CGNode cgNode = nodes.iterator().next();

		if (Util.calls(cgNode, this.getMethodReference(), callGraph)) {
			// it's recursive.
			LOG.info(this + " is recursive.");
			this.setRecursive(true);
		} else {
			// not recursive.
			LOG.info(this + " is not recursive.");
			this.setRecursive(false);
		}
	}

	/**
	 * Determines whether this {@link Function}'s body performs a (transitive) TensorFlow tensor computation, storing the result in
	 * {@link #hasTensorComputation}. When there is no call-graph node for the function, the result is left {@code null} (undetermined), so
	 * the precondition does not block hybridization. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/709.
	 *
	 * @param callGraph The call graph.
	 * @param pointerAnalysis The pointer analysis.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their producing-library origins (see
	 *        {@link Util#computeTensorTypedOrigins}), used to identify tensor-op results in the body.
	 */
	public void computeTensorComputation(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " performs a tensor computation.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " performs a tensor computation without a call graph node.");
			return;
		}

		// A function may have several call-graph nodes (context-sensitive copies, trampolines). It performs a tensor computation if any of
		// them does; sampling a single node can miss the op at an imprecise context.
		boolean performsTensorOp = nodes.stream()
				.anyMatch(cgNode -> Util.performsTensorFlowOp(cgNode, callGraph, pointerAnalysis, tensorTypedKeys));

		this.hasTensorComputation = performsTensorOp;

		// No tensor op found is an established absence only if every call the scan passed was resolved; an unresolved call may perform
		// a computation the scan cannot see.
		if (!performsTensorOp)
			this.tensorComputationUnresolved = nodes.stream()
					.anyMatch(cgNode -> Util.hasUnresolvedCall(cgNode, callGraph, pointerAnalysis));

		LOG.info(this + (performsTensorOp ? " performs a tensor computation."
				: this.tensorComputationUnresolved ? " performs no tensor computation the analysis can see, but has an unresolved call."
						: " performs no tensor computation."));
	}

	/**
	 * Selects {@link Transformation#CONVERT_TO_EAGER} with the given passing precondition, unless this hybrid function carries a supplied
	 * {@code input_signature}, in which case it is kept hybrid with {@link PreconditionFailure#HAS_SUPPLIED_INPUT_SIGNATURE} instead. Only
	 * the conversion is replaced; the checks that lead to it (side-effects, recursion) have already run as they would without a signature.
	 * The failure gives the rule's own reason for keeping the decorator. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/997.
	 * <p>
	 * A function that calls a graph-only API ({@link #getHasGraphOnlyCalls()}) is kept hybrid with
	 * {@link PreconditionFailure#HAS_GRAPH_ONLY_CALLS} before either, whichever hybrid-to-eager rule selected the conversion, since running
	 * the call eagerly breaks it (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1171).
	 * <p>
	 * A function exported as a SavedModel serving signature ({@link #getSavedModelSignature()}) without a supplied {@code input_signature}
	 * is kept hybrid with {@link PreconditionFailure#IS_SAVED_MODEL_SIGNATURE}, since TensorFlow builds a signature only from a
	 * {@code tf.function} (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1352). Under
	 * {@link PreconditionSuccess#P2}, such a function whose inferred input signature can be added to its decorator
	 * ({@link #addsSavedModelSignature()}) is reconfigured instead, with {@link PreconditionSuccess#P4}.
	 * <p>
	 * A function a caller passes a set ({@link #checkSetArguments}) is left hybrid as well, with no failure, since each such call raises
	 * and removing the decorator would make it run instead; its {@link Information#SET_ARGUMENT} warning says why
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1184).
	 * <p>
	 * Under {@link PreconditionSuccess#P2}, a function that {@linkplain #takesNoArguments() takes no arguments} is kept hybrid unless it is
	 * established to perform no tensor computation, with {@link PreconditionFailure#HAS_NO_PRIMITIVE_PARAMETERS} as its already-optimal
	 * verdict: it is traced once, so having no tensor parameter does not mean graph execution gains it nothing
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1329).
	 *
	 * @param precondition The precondition the conversion passes when it is selected.
	 */
	private void convertToEagerUnlessSignatureSupplied(PreconditionSuccess precondition) {
		if (TRUE.equals(this.getHasGraphOnlyCalls()))
			// Calls an API that works only while a graph is being built, which eagerly raises or returns None gradients (issue 1171).
			// A safety failure, so it holds whatever the rule that would have de-hybridized the function.
			this.addFailure(PreconditionFailure.HAS_GRAPH_ONLY_CALLS,
					"Can't de-hybridize a function that calls an API that works only while a graph is being built, such as tf.gradients "
							+ "or an optimizer's get_gradients; eagerly, it raises or returns None gradients.");
		else if (this.getHybridizationParameters().hasInputSignatureParam())
			this.addFailure(PreconditionFailure.HAS_SUPPLIED_INPUT_SIGNATURE, getSuppliedInputSignatureMessage(precondition));
		else if (TRUE.equals(this.getSavedModelSignature())) {
			// With no tensor parameter, the function is still a candidate for an inferred signature, since its parameters receiving
			// Python scalars may be specified as scalar tensors (issue 1352). Only P2 is admitted: under P3 and P6 a parameter is
			// tensor-typed, and a tensor parameter's specification is not what the issue changes.
			if (precondition == P2 && this.addsSavedModelSignature()) {
				// The P2 path already narrated its side-effect condition; the add path checks recursion besides (#1033).
				this.addInfo("This hybrid function is not recursive.");
				this.addTransformation(RECONFIGURE);
				this.setPassingPrecondition(P4);
			} else
				// Exported as a serving signature, which TensorFlow builds only from a tf.function, so with the decorator removed the
				// export raises whatever the callers pass (issue 1352). A safety failure, so it holds whichever rule would have
				// de-hybridized the function.
				this.addFailure(PreconditionFailure.IS_SAVED_MODEL_SIGNATURE,
						"Can't de-hybridize a function exported as a SavedModel signature; TensorFlow builds a signature only from a "
								+ "tf.function, so the export would raise.");
		} else if (TRUE.equals(this.hasSetArguments))
			// A caller passes a set, so each such call raises; removing the decorator would make it run instead, which no refactoring may
			// do. The function is left hybrid, and the SET_ARGUMENT warning says why (issue 1184).
			LOG.info(this + " is passed a set, so it is not de-hybridized by " + precondition + ".");
		else if (precondition == P2 && this.takesNoArguments()
				&& !(FALSE.equals(this.getHasTensorComputation()) && !this.isTensorComputationUnresolved())) {
			// A function that takes no arguments is traced once and its graph reused on every call, so having no tensor parameter says
			// nothing about whether graph execution pays: its tensors are captured, not passed. Only an established absence of tensor
			// computation lets P2 de-hybridize it; otherwise the developer's decorator is kept, and the already-optimal verdict reports
			// (issue 1329).
			this.addInfo(TRUE.equals(this.getHasTensorComputation())
					? "This hybrid function takes no arguments, so it is traced once, and it performs a tensor computation; it is kept hybrid."
					: "This hybrid function takes no arguments, so it is traced once, and the analysis can't establish that it performs no "
							+ "tensor computation; it is kept hybrid.");
			this.addFailure(PreconditionFailure.HAS_NO_PRIMITIVE_PARAMETERS,
					"Functions with no Python literal arguments may benefit from hybridization.");
		} else {
			this.addTransformation(CONVERT_TO_EAGER);
			this.setPassingPrecondition(precondition);
		}
	}

	/**
	 * Whether this hybrid function's decorator may be given an inferred input signature, but for a tensor dimension its body reads
	 * statically: input-signature inference is on, the function has no Python side-effects, is not recursive, is not a bound
	 * {@code tf.custom_gradient} method (issue 1000) and is not invoked through a distribution strategy (issue 928), and its inferred
	 * signature can be written ({@link #canEmitInferredInputSignature()}).
	 *
	 * @return True iff the reconfiguration is viable but for a statically read dimension.
	 */
	private boolean isReconfigurationOtherwiseViable() {
		return this.getInferInputSignatures() && !this.isBoundCustomGradientMethod() && !TRUE.equals(this.getReplicaInvoked())
				&& FALSE.equals(this.getHasPythonSideEffects()) && FALSE.equals(this.isRecursive()) && this.canEmitInferredInputSignature();
	}

	/**
	 * Whether this function, exported as a SavedModel signature with no tensor parameter, has an input signature to add to its decorator
	 * (issue 1352): input-signature inference is on, the function has a required parameter, and the gates of the add path
	 * ({@link PreconditionSuccess#P4}) hold ({@link #isReconfigurationOtherwiseViable()}). Inference runs whenever the first two do, so a
	 * parameter for which no specification is derived reports why, even when another gate declines. A scalar specification leaves no
	 * dimension for the body to read statically.
	 *
	 * @return True iff the inferred signature is added to this function's decorator.
	 */
	private boolean addsSavedModelSignature() {
		// A function whose parameters are all omittable or `self` has nothing to specify, and inference rejects it.
		if (!this.getInferInputSignatures() || this.getParameters().stream().allMatch(p -> p.isSelf() || p.hasDefault()))
			return false;

		// Run for its INFOs and blocking reasons, so that a declining parameter says why. The result is memoized, so the later reads of
		// the signature on the add path reuse it rather than infer again.
		this.inferInputSignature();
		return this.isReconfigurationOtherwiseViable();
	}

	/**
	 * The reason a hybrid function with a supplied {@code input_signature} is kept hybrid where the hybrid-to-eager rule with the given
	 * precondition would otherwise de-hybridize it.
	 *
	 * @param precondition The precondition the replaced conversion would have passed: {@link PreconditionSuccess#P2},
	 *        {@link PreconditionSuccess#P3}, or {@link PreconditionSuccess#P6}.
	 * @return The message of the {@link PreconditionFailure#HAS_SUPPLIED_INPUT_SIGNATURE} failure.
	 */
	private static String getSuppliedInputSignatureMessage(PreconditionSuccess precondition) {
		return switch (precondition) {
		case P2 -> "This hybrid function has a supplied input_signature, so its body receives tensors, and removing the decorator would change how its arguments are converted and validated; it is not de-hybridized.";
		case P3 -> "This hybrid function has a supplied input_signature, under which a primitive argument does not cause retracing; it is not de-hybridized.";
		case P6 -> "This hybrid function has a supplied input_signature, and removing the decorator would delete the validation and conversion of its arguments; it is not de-hybridized.";
		default -> throw new IllegalArgumentException("Not a hybrid-to-eager precondition: " + precondition + ".");
		};
	}

	/**
	 * True iff every non-{@code self} parameter's tensor classification is a determination, so that a "no tensor parameter" verdict is an
	 * established absence rather than a lack of evidence. A parameter with no abstract value
	 * ({@link TensorClassificationBasis#NO_ABSTRACT_VALUE}), one receiving a container that may hold elements the analysis does not list
	 * ({@link TensorClassificationBasis#INCOMPLETE_CONTAINER}), or one whose classification didn't run concluded nothing. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/997.
	 *
	 * @return True iff the parameters' non-tensor classifications are all determinations.
	 */
	public boolean isTensorParameterAbsenceEstablished() {
		return this.getParameters().stream().filter(p -> !p.isSelf()).map(Parameter::getTensorClassificationBasis)
				.noneMatch(b -> b == null || b == TensorClassificationBasis.NO_ABSTRACT_VALUE
						|| b == TensorClassificationBasis.INCOMPLETE_CONTAINER
						|| b == TensorClassificationBasis.CLASSIFICATION_DID_NOT_RUN);
	}

	/**
	 * True iff no tensor computation was found in this {@link Function}'s body, but the body (transitively) holds a call the call graph
	 * does not resolve, so the absence is not established.
	 *
	 * @return True iff the "no tensor computation" verdict rests on an incomplete scan.
	 */
	public boolean isTensorComputationUnresolved() {
		return this.tensorComputationUnresolved;
	}

	/**
	 * True iff this {@link Function}'s body performs a (transitive) TensorFlow tensor computation, {@code null} if undetermined.
	 *
	 * @return True iff this function performs a tensor computation, null if undetermined.
	 */
	public Boolean getHasTensorComputation() {
		return this.hasTensorComputation;
	}

	/**
	 * Computes whether this {@link Function}'s body (transitively) invokes an eager-only API (e.g. {@code Tensor.numpy()}), storing the
	 * result for {@link #getHasEagerOnlyCalls()}. Mirrors {@link #computeTensorComputation(CallGraph, PointerAnalysis, Map)}: when the
	 * function has no call-graph node, the result is left undetermined and the precondition neither blocks nor passes on it.
	 *
	 * @param callGraph The call graph.
	 * @param pointerAnalysis The pointer analysis.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their producing-library origins (see
	 *        {@link Util#computeTensorTypedOrigins}), used to scope a read of an eager-only tensor member to a tensor receiver.
	 */
	public void computeEagerOnlyCalls(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " calls an eager-only API.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " calls an eager-only API without a call graph node.");
			return;
		}

		// A function may have several call-graph nodes (context-sensitive copies, trampolines). It calls an eager-only API if any of
		// them does; sampling a single node can miss the call at an imprecise context.
		EagerOnlyCallAnalysis analysis = new EagerOnlyCallAnalysis(callGraph, pointerAnalysis, tensorTypedKeys);
		boolean eagerOnly = nodes.stream().anyMatch(analysis::callsEagerOnlyApi);

		this.hasEagerOnlyCalls = eagerOnly;

		LOG.info(this + (eagerOnly ? " calls an eager-only API." : " calls no eager-only APIs."));
	}

	/**
	 * True iff this {@link Function}'s body (transitively) invokes an eager-only API, {@code null} if undetermined.
	 *
	 * @return True iff this function calls an eager-only API, null if undetermined.
	 */
	public Boolean getHasEagerOnlyCalls() {
		return this.hasEagerOnlyCalls;
	}

	/**
	 * Computes whether this {@link Function}'s body, or code it calls, calls an API that works only while a graph is being built
	 * ({@link GraphOnlyCallAnalysis}), storing the result for {@link #getHasGraphOnlyCalls()}. When the function has no call-graph node,
	 * the result is left undetermined, mirroring {@link #computeEagerOnlyCalls(CallGraph, PointerAnalysis, Map)}.
	 *
	 * @param callGraph The call graph, holding the function's nodes.
	 * @param builder The call-graph builder, which the engine asks for the APIs a call invokes.
	 */
	public void computeGraphOnlyCalls(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " calls a graph-only API.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " calls a graph-only API without a call graph node.");
			return;
		}

		// A function may have several call-graph nodes; it calls a graph-only API if any of them does.
		GraphOnlyCallAnalysis analysis = new GraphOnlyCallAnalysis(callGraph, builder);
		this.hasGraphOnlyCalls = nodes.stream().anyMatch(analysis::callsGraphOnlyApi);

		LOG.info(this + (this.hasGraphOnlyCalls ? " calls a graph-only API." : " calls no graph-only APIs."));
	}

	/**
	 * True iff this {@link Function}'s body, or code it calls, calls an API that works only while a graph is being built, {@code null} if
	 * undetermined.
	 *
	 * @return True iff a call of a graph-only API is reachable from this function; null if undetermined.
	 */
	public Boolean getHasGraphOnlyCalls() {
		return this.hasGraphOnlyCalls;
	}

	/**
	 * Computes whether this {@link Function}'s body (transitively) applies a numpy/scipy API to a value flowing from its parameters,
	 * storing the result for {@link #getHasNumpyCallsOnParameters()}. Mirrors
	 * {@link #computeEagerOnlyCalls(CallGraph, PointerAnalysis, Map)}: when the function has no call-graph node, the result is left
	 * undetermined and the precondition neither blocks nor passes on it.
	 *
	 * @param callGraph The call graph.
	 * @param pointerAnalysis The pointer analysis.
	 * @param tensorTypeAnalysis The tensor-type analysis, consulted for the per-dimension shape staticness of numpy over a tensor's shape.
	 */
	public void computeNumpyCallsOnParameters(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			TensorTypeAnalysis tensorTypeAnalysis) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " applies numpy to its parameters.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " applies numpy to its parameters without a call graph node.");
			return;
		}

		// A function may have several call-graph nodes (context-sensitive copies, trampolines). It applies numpy to its parameters if
		// any of them does; sampling a single node can miss the flow at an imprecise context. The analysis instance indexes the
		// tensor-type analysis once and shares its scan memo across the nodes rather than rebuilding either per node.
		NumpyParameterFlowAnalysis numpyParameterFlowAnalysis = new NumpyParameterFlowAnalysis(callGraph, pointerAnalysis,
				tensorTypeAnalysis);
		boolean numpyOnParameters = nodes.stream()
				.anyMatch(cgNode -> numpyParameterFlowAnalysis.appliesNumpyToParameters(cgNode, this.isMethod()));

		this.hasNumpyCallsOnParameters = numpyOnParameters;

		LOG.info(this + (numpyOnParameters ? " applies numpy to its parameters." : " applies no numpy to its parameters."));

		// The same walk collects the shapes NumPy reads that are static in every context, which the emitted signature must keep static
		// (issue 1372).
		Set<StaticShapeReadAnalysis.AxisRead> numpyReads = new HashSet<>();

		for (CGNode cgNode : nodes)
			numpyReads.addAll(numpyParameterFlowAnalysis.staticShapeReads(cgNode, this.isMethod()));

		this.numpyStaticShapeReads = Collections.unmodifiableSet(numpyReads);

		// The same walk decides the untraceable Python uses (issue 1074), so its memo serves both.
		this.hasUntraceablePythonOnParameters = nodes.stream()
				.anyMatch(cgNode -> numpyParameterFlowAnalysis.appliesUntraceablePythonToParameters(cgNode, this.isMethod()));
	}

	/**
	 * True iff this {@link Function}'s body (transitively) applies Python to a parameter-flowing value in a way tracing cannot carry,
	 * {@code null} if undetermined (issue 1074).
	 *
	 * @return True iff this function applies untraceable Python to a tensor, null if undetermined.
	 */
	public Boolean getHasUntraceablePythonOnParameters() {
		return this.hasUntraceablePythonOnParameters;
	}

	/**
	 * True iff this {@link Function}'s body (transitively) applies a numpy/scipy API to a parameter-flowing value, {@code null} if
	 * undetermined.
	 *
	 * @return True iff this function applies numpy to its parameters, null if undetermined.
	 */
	public Boolean getHasNumpyCallsOnParameters() {
		return this.hasNumpyCallsOnParameters;
	}

	/**
	 * True iff this {@link Function} passes NumPy a shape that is static in every analysis context, but that the input signature it would
	 * be emitted with does not keep static (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1372). A trace sees the
	 * signature's shapes rather than an argument's, so an axis the signature leaves {@code None} is {@code None} in the shape NumPy reads,
	 * and the call raises. A read whose source tensor is no parameter can't be attributed to an axis of the signature, so it is kept static
	 * only by a fully static signature ({@link #isUnresolvedRead}). With no signature emitted, the bare decorator traces each call with its
	 * own shapes, and the decorator a conversion writes never relaxes them ({@link #convertToHybrid()}), so a read static in every context
	 * stays static and the function is not refused on its account. A read of a function this one calls is attributed to this one's
	 * parameters by the walk, so a caller emitted with a signature is refused when the signature leaves its callee's read axis
	 * {@code None}.
	 *
	 * @return True iff a NumPy call's static shape read is not kept static by the emitted signature.
	 */
	private boolean appliesNumpyToShapesUnfixedBySignature() {
		if (this.numpyStaticShapeReads.isEmpty())
			return false;

		Optional<InputSignature> emitted = this.emittedInputSignature();

		return emitted.isPresent() && this.numpyStaticShapeReads.stream().anyMatch(this::isUnresolvedRead);
	}

	/**
	 * Why converting this eager {@link Function} withholds its inferred input signature and writes a bare decorator, if it does: it is
	 * reached through the replica dispatch (issue 928), whose call does not preserve the declared argument structure, or the signature
	 * leaves unresolved an axis the body reads statically (issue 811). The one decision both {@link #check()}'s conversion and
	 * {@link #emittedInputSignature()} read, so the numpy check judges the signature the conversion writes (issue 1372). Both facts are
	 * computed before the check, in the same region as the numpy reads; an undetermined one withholds nothing, on both paths alike.
	 *
	 * @return The reason the signature is withheld, or {@link Optional#empty()} when it is not.
	 */
	private Optional<AbsenceReason> conversionWithholdsSignature() {
		if (TRUE.equals(this.getReplicaInvoked()))
			return Optional.of(AbsenceReason.WITHHELD_REPLICA_INVOKED);

		if (TRUE.equals(this.getHasUnresolvedStaticallyReadAxes()))
			return Optional.of(AbsenceReason.WITHHELD_STATICALLY_READ_AXES);

		return Optional.empty();
	}

	/**
	 * The input signature converting this eager {@link Function} would emit into its new decorator: the inferred one, unless inference is
	 * off, the inference was blocked, its names are not reachable under the file's import shape (issue 1018), or the conversion withholds
	 * it, for the replica dispatch (issue 928) or for an axis the body reads statically and the signature leaves unresolved (issue 811), as
	 * {@link #check()} does once the conversion is decided. The decorator a conversion writes never relaxes retracing.
	 *
	 * @return The signature a conversion would emit, or {@link Optional#empty()} when it would emit a bare decorator.
	 */
	private Optional<InputSignature> emittedInputSignature() {
		if (!this.getInferInputSignatures() || this.conversionWithholdsSignature().isPresent())
			return Optional.empty();

		try {
			return this.canEmitInferredInputSignature() ? this.inferInputSignature().signature() : Optional.empty();
		} catch (IllegalStateException _) {
			// Inference's degenerate no-parameter state, as in `computeUnresolvedStaticallyReadAxes`: nothing is emitted.
			return Optional.empty();
		}
	}

	/**
	 * Callees whose result is a {@code tf.Operation} rather than a Tensor. A function returning one cannot be traced at all, so it is not a
	 * hybridization candidate (issue 929).
	 * <p>
	 * This is an ENUMERATION AND IT IS NOT COMPLETE. An Operation reached by any route not named here passes unnoticed, so a green check is
	 * not evidence that a function is safe to decorate, only that it does not return an Operation by one of these. The complete form is a
	 * type query, and wala/ML#864 supplies it for exactly these four callees as of Ariadne 0.52.91: the swap there changes the mechanism
	 * and not the verdict. It does not remove this set, because a producer the engine does not model still passes silently and this
	 * enumeration is what catches one.
	 * <p>
	 * Every entry was confirmed by decorating a function that returns it and observing the {@code TypeError}, rather than by reasoning
	 * about which APIs sound operation-like. That distinction removed a member: {@code tf.summary.scalar} reads as an operation producer
	 * and is not one, returning a boolean Tensor that decorates and runs, so excluding such a function would decline traceable work.
	 * <p>
	 * The entries other than {@code group} and {@code no_op} yield an operation only under tracing and {@code None} eagerly. They belong
	 * here regardless, because decoration is what puts the function under tracing: the conditional branch is the one a hybridized function
	 * takes.
	 */
	private static final Set<String> OPERATION_PRODUCING_CALLEES = Set.of("group", "no_op", "assert_equal", "print");

	/**
	 * The {@code tf.Variable} methods that perform an assignment. Reading {@code op} on what one of them returns yields the Operation that
	 * carries the assignment out, which is the form issue 929 reports.
	 * <p>
	 * Every entry was confirmed the way {@link #OPERATION_PRODUCING_CALLEES}'s were, by decorating a function returning it and observing
	 * the {@code TypeError}. As there, the list IS NOT COMPLETE.
	 * <p>
	 * Unlike that set, these are matched without reaching a TensorFlow root. The receiver is the variable being assigned, and its type is
	 * not available here, so the spelling is all there is to go on: a non-TensorFlow object with a method of one of these names whose
	 * result carries an {@code op} attribute would be refused a conversion that is sound. Requiring the trailing {@code op} read narrows
	 * that considerably, but the residual is real.
	 * <p>
	 * DO NOT DELETE THIS ARM FOR wala/ML#864. That issue models {@code group}, {@code no_op}, {@code print}, and {@code assert_equal}, and
	 * none of the methods named here: as of Ariadne 0.52.91 the assignment family is unmodeled entirely, so {@code v.assign_add(1.0)}
	 * resolves to nothing at all rather than to something whose {@code op} field could be read. Issue 929's own minimal reproduction is
	 * {@code return v.assign_add(1.0).op}, so swapping this arm for that type query would stop the check catching the case it was written
	 * for. A separate change to model these six is in progress upstream; until a release carries it, this is the only arm that sees them.
	 */
	private static final Set<String> ASSIGNMENT_CALLEES = Set.of("assign", "assign_add", "assign_sub", "scatter_add", "scatter_sub",
			"scatter_update");

	/**
	 * Whether every value this {@link Function} can return is a {@code tf.Operation}.
	 * <p>
	 * The predicate is ALL rather than ANY, deliberately. A function whose returns are an Operation on one path and a Tensor on another is
	 * not one this check can decide, and deciding it either way is worse than declining to: declaring it an Operation refuses a conversion
	 * that may be sound, and declaring it a Tensor permits one that cannot work. Only a function returning nothing else is declined.
	 * <p>
	 * A path is a {@code return} statement or the end of the body, since control reaching the end returns {@code None}. Whether the end is
	 * reachable is answered by {@link #terminates(stmtType[])}, which approximates rather than analyzes control flow, so a function this
	 * reports on is one whose every <em>examined</em> path returns an Operation.
	 * <p>
	 * A function with no {@code return} statement returns {@code None}, which the tracer accepts, so it is not an Operation returner.
	 *
	 * @return {@code true} when the function returns an Operation on every returning path.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/929">Issue 929</a>
	 */
	private boolean returnsOperation() {
		FunctionDef functionDef = this.getFunctionDefinition().getFunctionDef();
		List<exprType> returned = new ArrayList<>();

		// A bare `return` yields None, which is not an Operation. Recorded separately because it contributes no expression to test, and
		// dropping it would let a function that returns None on one path and an Operation on another satisfy "all returns are
		// Operations" on the strength of the paths that happen to carry a value.
		boolean[] returnsNone = { false };

		try {
			functionDef.traverse(new VisitorBase() {

				@Override
				public void traverse(SimpleNode node) throws Exception {
					node.traverse(this);
				}

				@Override
				protected Object unhandled_node(SimpleNode node) throws Exception {
					return null;
				}

				@Override
				public Object visitFunctionDef(FunctionDef node) throws Exception {
					// Do not descend: a `return` inside a nested definition belongs to that function, not this one. Counting it here
					// would decline or clear the wrong function, and the outer one's own returns would be judged by the inner one's.
					return node == functionDef ? super.visitFunctionDef(node) : null;
				}

				@Override
				public Object visitReturn(Return node) throws Exception {
					if (node.value != null)
						returned.add(node.value);
					else
						returnsNone[0] = true;

					return super.visitReturn(node);
				}
			});
		} catch (Exception e) {
			LOG.warn("Can't walk the returns of: " + this + ".", e);
			return false;
		}

		// No valued return at all, or some path returning None, means not every return is an Operation. The tracer accepts None, so
		// such a function is not one this check declines. Falling off the end of the body returns None just as a bare `return` does,
		// and collecting `return` statements cannot see that path, so the body is asked separately whether control can reach its end.
		// The two spellings of one situation have to reach the same verdict.
		if (returned.isEmpty() || returnsNone[0] || !terminates(functionDef.body))
			return false;

		return returned.stream().allMatch(Function::isOperationValued);
	}

	/**
	 * Whether the given returned expression is an Operation, either by one of the forms {@link #OPERATION_PRODUCING_CALLEES} names or by an
	 * {@code op} attribute read on something TensorFlow-rooted or on one of the assignments {@link #ASSIGNMENT_CALLEES} names.
	 *
	 * @param value The returned expression.
	 * @return {@code true} when the expression is a recognized Operation producer.
	 */
	private static boolean isOperationValued(exprType value) {
		// Both forms are scoped to TensorFlow-rooted expressions. Matching on the trailing name alone would decline a function
		// returning any `group(...)` or `print(...)`, or reading any attribute named `op`, whatever library it belongs to, which
		// refuses conversions that are perfectly sound. The rule is about what TensorFlow returns, not about a spelling.
		// The rooted form alone would leave the reported case uncaught. Reaching the module by walking attribute links requires an
		// unbroken chain of them, and an assignment interposes a call, so `v.assign_add(1.0).op` roots at the variable rather than at
		// TensorFlow and no chain reaches it. That expression is the issue's own reproduction.
		if (value instanceof Attribute attribute && attribute.attr instanceof NameTok name && "op".equals(name.id))
			return isTensorFlowRooted(attribute.value) || isAssignmentCall(attribute.value);

		if (value instanceof Call call && call.func instanceof Attribute callee && callee.attr instanceof NameTok name)
			return OPERATION_PRODUCING_CALLEES.contains(name.id) && isTensorFlowRooted(call.func);

		return false;
	}

	/**
	 * Whether the given expression is a call to one of the assignments {@link #ASSIGNMENT_CALLEES} names.
	 *
	 * @param value The expression to examine.
	 * @return {@code true} when the expression performs an assignment.
	 */
	private static boolean isAssignmentCall(exprType value) {
		return value instanceof Call call && call.func instanceof Attribute callee && callee.attr instanceof NameTok name
				&& ASSIGNMENT_CALLEES.contains(name.id);
	}

	/**
	 * Whether control leaves the given suite on every path, rather than reaching its end. Where control can reach the end, the function
	 * returns {@code None} there, which the tracer accepts, so a function whose body can be run off the end is not a function every return
	 * of which is an Operation.
	 * <p>
	 * The shapes decided here are a trailing {@code return} or {@code raise}, and a trailing {@code if} whose branches both leave. Every
	 * other shape is reported as reaching the end. That is an approximation and not a control-flow analysis: a loop no iteration exits, or
	 * a {@code try} whose handlers all return, leaves on every path and is reported as not doing so. The consequence is the check declining
	 * to decide rather than deciding wrongly, which is the direction the ALL rule already takes when paths disagree.
	 *
	 * @param suite The statements to examine.
	 * @return {@code true} when control cannot reach the end of the suite.
	 */
	private static boolean terminates(stmtType[] suite) {
		if (suite == null || suite.length == 0)
			return false;

		stmtType last = suite[suite.length - 1];

		if (last instanceof Return || last instanceof Raise)
			return true;

		// An `if` decides only when it has an `else`. Without one the untaken branch continues past the statement, and an `elif` chain
		// is a nested `if` in that position, so the same question asked of it answers the whole chain.
		if (last instanceof If branch) {
			suiteType orelse = branch.orelse;
			return orelse != null && terminates(branch.body) && terminates(orelse.body);
		}

		return false;
	}

	/**
	 * The declaring class of the synthetic node the engine uses to model {@code tf.distribute.Strategy.run}. A function invoked through
	 * that node receives the arguments {@code run} distributes rather than the ones its declaration names.
	 * <p>
	 * Only the plain spelling is matched. The {@code $}-prefixed form elsewhere in this package is the method trampoline of a
	 * <em>summarized</em> endpoint, and the dispatch is modeled as a synthetic node rather than a summary: no {@code $} variant of it
	 * appears in the call graph. Should that modeling change, this check stops firing rather than failing, which is why the coupling is
	 * stated on the issue rather than left implicit.
	 */
	private static final String DISTRIBUTE_RUN_CLASS_NAME = "Ltensorflow/distribute/run/run";

	/**
	 * Computes whether this {@link Function} is reached through {@code tf.distribute.Strategy.run}, storing the result for
	 * {@link #getReplicaInvoked()}. That call path does not preserve the declared argument structure: a single structured parameter arrives
	 * as separate positional arguments, so an emitted signature describes a calling convention that will not be used and the function
	 * raises on arity before any argument is examined. A direct call to the same function with the same signature succeeds, so this is a
	 * property of the caller rather than of the specification. A method passed bound is reached through the instance-method trampoline that
	 * binds its receiver, so the trampoline's callers count as the method's.
	 *
	 * @param callGraph The call graph, queried in the caller direction.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/928">Issue 928</a>
	 */
	public void computeReplicaInvoked(CallGraph callGraph) {
		// Without an emitted signature there is nothing to withhold, so the caller walk is not worth doing. The verdict is left UNSET
		// rather than set to FALSE: no caller was examined, and "not examined" is not "examined and found not to be the dispatch".
		// Setting FALSE here would report evidence that was never gathered, which is the distinction this check exists to preserve.
		if (!this.getInferInputSignatures())
			return;

		Set<CGNode> nodes;

		try {
			// Queried directly rather than through the shared `getNodes` helper, which logs at ERROR when the set is empty. Here an
			// empty set is the expected undetermined outcome for a function nothing calls, not a fault, and an error line for it
			// would be noise on a path this check takes routinely.
			nodes = callGraph.getNodes(this.getMethodReference());
		} catch (CoreException e) {
			// Undeterminable; leave the verdict unset so nothing is withheld on an unresolved reference.
			LOG.warn("Can't determine whether " + this + " is reached through the replica dispatch.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node: no caller is visible, so absence of evidence is not evidence of absence.
			LOG.info("Can't determine whether " + this + " is reached through the replica dispatch without a call graph node.");
			return;
		}

		for (CGNode node : nodes)
			for (CGNode predecessor : Iterator2Iterable.make(callGraph.getPredNodes(node))) {
				if (isReplicaDispatch(predecessor)) {
					this.replicaInvoked = TRUE;
					return;
				}

				// A method passed bound, as in `strategy.run(self.step, ...)`, is called by the instance-method trampoline the engine
				// interposes to bind its receiver, and the dispatch calls the trampoline.
				if (predecessor.getMethod().getDeclaringClass() instanceof PythonInstanceMethodTrampoline)
					for (CGNode caller : Iterator2Iterable.make(callGraph.getPredNodes(predecessor)))
						if (isReplicaDispatch(caller)) {
							this.replicaInvoked = TRUE;
							return;
						}
			}

		this.replicaInvoked = FALSE;
	}

	/**
	 * True iff {@code node} is the engine's model of {@code tf.distribute.Strategy.run}.
	 *
	 * @param node The call-graph node to check.
	 * @return True iff {@code node} is the replica dispatch.
	 */
	private static boolean isReplicaDispatch(CGNode node) {
		return DISTRIBUTE_RUN_CLASS_NAME.equals(node.getMethod().getDeclaringClass().getName().toString());
	}

	/**
	 * The engine type names of the Keras classes whose {@code call} overrides Keras dispatches to: the summary classes of {@code Layer} and
	 * {@code Model}. The other spellings of a model base ({@code tf.keras.Model}, {@code tf.keras.Sequential}, the private
	 * {@code tensorflow.python.keras} module) are summary classes whose superclass chain reaches {@code Ltensorflow/keras/models/Model}.
	 */
	static final Set<TypeName> KERAS_CALLABLE_TYPE_NAMES = Set.of(TypeName.string2TypeName("Ltensorflow/keras/layers/Layer"),
			TypeName.string2TypeName("Ltensorflow/keras/models/Model"));

	/**
	 * Computes whether this function's enclosing class transitively extends the Keras {@code Layer} or {@code Model} class as the engine
	 * models it, storing the result for {@link #isKerasCallOverride()}, whose only source it is
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1107). The bases are the engine's: a base the program defines
	 * is followed to its own bases, and a base imported from TensorFlow resolves to the summary class its fully qualified name names, whose
	 * superclass the summary declares. So a base resolves however it was imported or aliased, and without walking TensorFlow's sources.
	 * <p>
	 * PyDev's class hierarchy stops at a base it can't resolve, and a base written through {@code tf.keras} is one: it then sees only the
	 * base's own last segment, so {@code tf.keras.Sequential} answers {@code Sequential}, not {@code Model} (issue 1099), and a
	 * program-defined class merely named {@code Layer} answers {@code Layer}. The engine's walk reaches {@code Model} through the summary's
	 * superclass chain, and {@code Layer} from the built-in layers the engine summarizes ({@code BatchNormalization}, {@code Dense}, ...),
	 * whose summaries declare it as their superclass (https://github.com/wala/ML/issues/1098). Since
	 * https://github.com/wala/ML/issues/1127, it also reaches {@code Layer} or {@code Model} through the other spellings of the Keras
	 * bases, the standalone {@code keras} package, {@code tensorflow.python.keras}, and {@code tf.compat.v1} and {@code v2}, and from
	 * built-in layers that alias a summarized one, such as {@code MaxPooling2D} for {@code MaxPool2D}. A base with no summary class, or
	 * whose summary declares no superclass, resolves to nothing here, and the class is not recognized.
	 *
	 * @param callGraph The call graph, whose class hierarchy holds the engine's classes.
	 * @throws CoreException If this function's declaring class can't be determined.
	 */
	public void computeExtendsKerasCallableClass(CallGraph callGraph) throws CoreException {
		if (!(this.getFunctionDefinition().getFunctionDef().parent instanceof ClassDef))
			return;

		// The function's own type is its class's type followed by its name.
		String functionTypeName = this.getDeclaringClass().getName().toString();
		TypeName classTypeName = TypeName.string2TypeName(functionTypeName.substring(0, functionTypeName.lastIndexOf('/')));

		this.extendsKerasCallableClass = !Collections.disjoint(getClassAndBaseNames(callGraph.getClassHierarchy(), classTypeName),
				KERAS_CALLABLE_TYPE_NAMES);
	}

	/**
	 * The engine type names of a class and of every base it transitively declares, as the engine's class hierarchy models them: a base the
	 * program defines is followed to its own bases, and a base imported from TensorFlow resolves to the summary class its fully qualified
	 * name names, whose superclass the summary declares. A name the walk reaches is included whether or not it is a class of the hierarchy,
	 * but only a class's bases are followed. Every class's declared bases and its superclass are both followed: the engine records a single
	 * superclass per class, so a base after it under multiple inheritance is reached only through the declared bases, while a class that
	 * records no bases, such as {@code object} or a summary's class shell that declares none, reaches its parent only through its
	 * superclass.
	 *
	 * @param classHierarchy The engine's class hierarchy.
	 * @param classTypeName The type name of the class to start from.
	 * @return The type names of the class and its transitive bases.
	 */
	static Set<TypeName> getClassAndBaseNames(IClassHierarchy classHierarchy, TypeName classTypeName) {
		return getClassAndBaseNames(classHierarchy, TypeReference.findOrCreate(PythonTypes.pythonLoader, classTypeName));
	}

	/**
	 * The engine type names of a class and of every base it transitively declares, as
	 * {@link #getClassAndBaseNames(IClassHierarchy, TypeName)} walks them, starting from the class {@code classType} names in its own
	 * loader.
	 *
	 * @param classHierarchy The engine's class hierarchy.
	 * @param classType The type of the class to start from.
	 * @return The type names of the class and its transitive bases.
	 */
	// TODO: Ask the class hierarchy whether a class is a subclass of a base once a class with several bases is a subtype of each
	// (https://github.com/wala/ML/issues/1171), instead of walking its declared bases here.
	static Set<TypeName> getClassAndBaseNames(IClassHierarchy classHierarchy, TypeReference classType) {
		Set<TypeName> ret = new HashSet<>();
		Set<TypeName> seen = new HashSet<>();
		Deque<TypeReference> worklist = new ArrayDeque<>();
		worklist.add(classType);

		while (!worklist.isEmpty()) {
			TypeReference reference = worklist.remove();
			TypeName name = reference.getName();
			ret.add(name);

			IClass cls = classHierarchy.lookupClass(reference);

			// A diamond reaches a shared base along each path, and its bases were already queued. A name with no class is not followed:
			// a caller's first name may be derived from another type's, and the bases are resolved at the loader
			// (https://github.com/wala/ML/issues/1006), whose cross-module resolution depends on translation order
			// (https://github.com/wala/ML/issues/944), so neither is promised to be a class of the hierarchy.
			if (cls == null || !seen.add(name))
				continue;

			// Every declared base, not only the superclass, so a Keras base after the first under multiple inheritance is reached. Each
			// resolves in the loader of the class declaring it.
			if (cls instanceof IPythonClass pythonClass)
				for (TypeName base : pythonClass.getBaseTypeNames())
					worklist.add(TypeReference.findOrCreate(cls.getClassLoader().getReference(), base));

			// The superclass too, for a class that records no bases, such as a summary's class shell that declares none, or one outside
			// the Python loader's modeled classes.
			if (cls.getSuperclass() != null)
				worklist.add(cls.getSuperclass().getReference());
		}

		return ret;
	}

	/**
	 * Computes whether this function is exported as a SavedModel serving signature (issue 1352): its own object, or a {@code tf.function}
	 * wrapping it, is a save call's {@code signatures} value, an entry of a container passed there, or the receiver of a
	 * {@code get_concrete_function} call giving either. The function's own object has the type of its declaring-class reference.
	 *
	 * @param exportAnalysis The program's exports.
	 * @see ExportAnalysis#isSignature(TypeReference)
	 */
	public void computeSavedModelSignature(ExportAnalysis exportAnalysis) {
		TypeReference functionType;

		try {
			functionType = this.getDeclaringClass();
		} catch (CoreException e) {
			LOG.warn("Can't determine whether " + this + " is exported as a SavedModel signature.", e);
			return;
		}

		this.savedModelSignature = exportAnalysis.isSignature(functionType);
		LOG.info(this + (this.savedModelSignature ? " is" : " is not") + " exported as a SavedModel signature.");
	}

	/**
	 * Whether this {@link Function} is exported as a SavedModel serving signature (issue 1352).
	 *
	 * @return {@code TRUE} when it is found passed as a save call's {@code signatures}, {@code FALSE} when it is not, or {@code null} when
	 *         not computed, as for a function that is not hybrid.
	 * @see #computeSavedModelSignature(ExportAnalysis)
	 */
	public Boolean getSavedModelSignature() {
		return this.savedModelSignature;
	}

	/**
	 * Computes what each positional, non-{@code self} parameter receives as a Python scalar (issue 1352): the engine's reading in each of
	 * this function's nodes ({@link PythonScalarDTypes#ofValue}), joined over the nodes by {@link #joinScalarDTypes}. Read only for a
	 * function exported as a SavedModel signature, whose parameters receiving Python scalars may then be specified as scalar tensors.
	 *
	 * @param callGraph The call graph.
	 * @param builder The builder, whose pointer analysis is complete.
	 * @see <a href="https://github.com/wala/ML/issues/1459">wala/ML#1459</a>
	 */
	public void computeScalarDTypes(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			LOG.warn("Can't determine what the parameters of " + this + " receive as Python scalars.", e);
			return;
		}

		Map<Parameter, ScalarDType> ret = new HashMap<>();

		for (Parameter param : this.getParameters()) {
			if (param.isSelf() || param.isKeywordOnly())
				continue;

			// The first parameter of a node is the function object itself, so declaration index i is parameter i + 1.
			int position = param.getIndex() + 1;
			List<ScalarDType> readings = new ArrayList<>();

			for (CGNode node : nodes) {
				IR ir = node.getIR();
				readings.add(ir == null || position >= ir.getNumberOfParameters() ? ScalarDType.UNKNOWN
						: PythonScalarDTypes.ofValue(builder, node, ir.getParameter(position)));
			}

			ScalarDType joined = joinScalarDTypes(readings);
			LOG.info("Parameter " + param.getName() + " of " + this + " receives, as a Python scalar: " + joined + ".");
			ret.put(param, joined);
		}

		this.scalarDTypes = ret;
	}

	/**
	 * Joins the engine's readings of a parameter in each of a function's nodes (issue 1352), as the engine joins the members of one
	 * points-to set. The join is {@link Kind#UNKNOWN} when some reading is, and otherwise {@link Kind#NOT_SCALAR} when some reading is. It
	 * is {@link Kind#INT_OF_UNKNOWN_VALUE} when some reading is and every other is an integer dtype. Otherwise, readings of one dtype join
	 * to that dtype, and readings of several to {@link Kind#MIXED} with all of them. An {@code int} of unknown value beside a reading of
	 * another dtype, such as a {@code float}, adds both integer dtypes it may convert to, so that reading's dtype is not lost. No readings
	 * join to {@link Kind#UNKNOWN}.
	 *
	 * @param readings The readings, one per node.
	 * @return The join.
	 */
	private static ScalarDType joinScalarDTypes(Collection<ScalarDType> readings) {
		if (readings.isEmpty())
			return ScalarDType.UNKNOWN;

		Set<Kind> kinds = EnumSet.noneOf(Kind.class);
		Set<DType> dtypes = EnumSet.noneOf(DType.class);

		for (ScalarDType reading : readings) {
			kinds.add(reading.kind());
			dtypes.addAll(reading.dtypes());
		}

		for (Kind kind : List.of(Kind.UNKNOWN, Kind.NOT_SCALAR))
			if (kinds.contains(kind))
				return new ScalarDType(kind, Set.of());

		if (kinds.contains(Kind.INT_OF_UNKNOWN_VALUE)) {
			if (EnumSet.of(DType.INT32, DType.INT64).containsAll(dtypes))
				return new ScalarDType(Kind.INT_OF_UNKNOWN_VALUE, Set.of());

			dtypes.add(DType.INT32);
			dtypes.add(DType.INT64);
		}

		return new ScalarDType(dtypes.size() == 1 ? Kind.SCALAR : Kind.MIXED, Set.copyOf(dtypes));
	}

	/**
	 * Computes whether each required, positional, non-{@code self} parameter not classified as a tensor receives only values TensorFlow
	 * converts to a tensor under an {@code input_signature} (issue 1400). A parameter whose engine readings as a Python scalar
	 * ({@link PythonScalarDTypes#ofValue}), joined over this function's nodes by {@link #joinScalarDTypes}, are numbers is convertible, as
	 * {@link #isPythonNumber(ScalarDType)} reads them. Otherwise, it is convertible when, in every node, its points-to set is nonempty, and
	 * the values in all of them are of one kind, so that one {@code TensorSpec} fits them: all {@code str} constants, or all lists
	 * convertible to a tensor ({@link #listShape}) of one rank, whose lengths may differ, since a dimension of unknown size fits them. A
	 * node whose IR can't be read leaves the parameter not convertible.
	 *
	 * @param callGraph The call graph.
	 * @param builder The builder, whose pointer analysis is complete.
	 * @see #isSignatureCandidate()
	 */
	public void computeConvertibleParameters(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			LOG.warn("Can't determine whether the parameters of " + this + " receive values convertible to tensors.", e);
			return;
		}

		PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
		Map<Parameter, Boolean> ret = new HashMap<>();

		for (Parameter param : this.getParameters()) {
			if (param.isSelf() || param.isKeywordOnly() || param.hasDefault() || TRUE.equals(param.isTensor()))
				continue;

			// The first parameter of a node is the function object itself, so declaration index i is parameter i + 1.
			int position = param.getIndex() + 1;
			List<ScalarDType> readings = new ArrayList<>();
			boolean convertibleValues = !nodes.isEmpty();
			boolean strings = false;
			Set<Integer> ranks = new HashSet<>();

			for (CGNode node : nodes) {
				IR ir = node.getIR();

				if (ir == null || position >= ir.getNumberOfParameters()) {
					readings.add(ScalarDType.UNKNOWN);
					convertibleValues = false;
					continue;
				}

				int value = ir.getParameter(position);
				readings.add(PythonScalarDTypes.ofValue(builder, node, value));

				OrdinalSet<InstanceKey> pointsToSet = pointerAnalysis
						.getPointsToSet(pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, value));

				convertibleValues &= !pointsToSet.isEmpty();

				for (InstanceKey instanceKey : pointsToSet)
					if (isStringConstant(instanceKey))
						strings = true;
					else {
						List<Set<Object>> shape = listShape(instanceKey, pointerAnalysis, new HashSet<>());

						if (shape == null)
							convertibleValues = false;
						else
							ranks.add(shape.size());
					}
			}

			// One kind of value, so that one `TensorSpec` fits them all: strings, or lists of one rank, whose lengths may differ.
			convertibleValues &= strings != !ranks.isEmpty() && ranks.size() <= 1;

			boolean convertible = isPythonNumber(joinScalarDTypes(readings)) || convertibleValues;

			LOG.info("Parameter " + param.getName() + " of " + this + (convertible ? " receives" : " may not receive")
					+ " only values convertible to tensors.");
			ret.put(param, convertible);
		}

		this.convertibleParameters = ret;
	}

	/**
	 * The fields of a list's object catalog that hold elements stored other than at a constant index: by {@code append}, by a
	 * concatenation, a repetition or {@code +=}, and at an index the engine can't read. A list whose catalog names one has no length the
	 * catalog shows.
	 */
	private static final Set<String> LIST_CONTENTS_FIELDS = Set.of(PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD,
			PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD,
			PythonSSAPropagationCallGraphBuilder.LIST_UNREAD_INDEX_STORES_FIELD);

	/**
	 * The shape of the tensor TensorFlow converts the given list to under an {@code input_signature} (issue 1400), as the list's object
	 * catalog shows it, or {@code null} if the value isn't such a list or its contents are unknown. A list converts when every element its
	 * catalog holds is a Python number ({@link PythonScalarDTypes#of}), or every element is such a list and all of them have one shape, so
	 * that the result isn't ragged. Each dimension of the shape is the set of constant indices the catalog names at that depth, or
	 * {@code null} at the outermost depth when the list also holds elements stored otherwise ({@link #LIST_CONTENTS_FIELDS}), so that its
	 * length is unknown; a nested list must show its length.
	 * <p>
	 * A catalog entry that isn't a constant is a store at a computed index, so the list's contents are unknown. TODO: A list whose catalog
	 * is empty is unknown too: the engine doesn't model {@code extend}, which leaves the catalog empty
	 * (https://github.com/wala/ML/issues/1070). For the same reason, a list holding constant-index elements that is then extended is read
	 * by those elements alone.
	 *
	 * @param instanceKey The value.
	 * @param pointerAnalysis The pointer analysis.
	 * @param path The lists enclosing the value, so that a list holding itself isn't examined forever.
	 * @return The shape, one index set per depth, or {@code null} if the value isn't a list convertible to a tensor.
	 */
	private static List<Set<Object>> listShape(InstanceKey instanceKey, PointerAnalysis<InstanceKey> pointerAnalysis,
			Set<InstanceKey> path) {
		if (!(instanceKey instanceof AllocationSiteInNode || instanceKey instanceof ScopeMappingInstanceKey
				|| instanceKey instanceof ConcreteTypeKey) || !(pointerAnalysis.getHeapModel() instanceof AstPointerKeyFactory factory))
			return null;

		InstanceKey list = instanceKey instanceof ConcreteTypeKey ? instanceKey : getAllocationSiteInNode(instanceKey);

		if (!PythonTypes.list.equals(list.concreteType().getReference()) || !path.add(list))
			return null;

		try {
			Set<Object> indices = new HashSet<>();
			boolean knownLength = true;
			boolean numbers = false;
			List<Set<Object>> elementShape = null;

			for (InstanceKey entry : pointerAnalysis.getPointsToSet(factory.getPointerKeyForObjectCatalog(list))) {
				if (!(entry instanceof ConstantKey<?> name))
					return null;

				if (LIST_CONTENTS_FIELDS.contains(name.getValue()))
					knownLength = false;
				else
					indices.add(name.getValue());

				for (Iterator<PointerKey> it = factory.getPointerKeysForReflectedFieldRead(list, entry); it.hasNext();)
					for (InstanceKey element : pointerAnalysis.getPointsToSet(it.next()))
						if (isPythonNumber(PythonScalarDTypes.of(element)))
							numbers = true;
						else {
							List<Set<Object>> shape = element instanceof ConstantKey<?> ? null : listShape(element, pointerAnalysis, path);

							if (shape == null || shape.contains(null) || elementShape != null && !elementShape.equals(shape))
								return null;

							elementShape = shape;
						}
			}

			// Unknown contents, as for an empty catalog, or numbers beside lists, which don't convert together.
			if (numbers == (elementShape != null))
				return null;

			List<Set<Object>> ret = new ArrayList<>();
			ret.add(knownLength ? indices : null);

			if (elementShape != null)
				ret.addAll(elementShape);

			return ret;
		} finally {
			path.remove(list);
		}
	}

	/** Returns true iff the given value is a {@code str} constant. */
	private static boolean isStringConstant(InstanceKey instanceKey) {
		return instanceKey instanceof ConstantKey<?> constantKey && constantKey.getValue() instanceof String;
	}

	/**
	 * Returns true iff the given reading is of a Python {@code int}, {@code float} or {@code bool}: one dtype ({@link Kind#SCALAR}),
	 * several ({@link Kind#MIXED}), or an {@code int} of unknown value ({@link Kind#INT_OF_UNKNOWN_VALUE}).
	 */
	private static boolean isPythonNumber(ScalarDType reading) {
		return EnumSet.of(Kind.SCALAR, Kind.MIXED, Kind.INT_OF_UNKNOWN_VALUE).contains(reading.kind());
	}

	/**
	 * Whether this {@link Function} is reached through {@code tf.distribute.Strategy.run}.
	 *
	 * @return {@code TRUE} when some caller is the replica dispatch, {@code FALSE} when none is, or {@code null} when no caller could be
	 *         examined.
	 * @see #computeReplicaInvoked(CallGraph)
	 */
	public Boolean getReplicaInvoked() {
		return this.replicaInvoked;
	}

	/**
	 * Computes whether a parameter axis that this {@link Function}'s body (transitively) reads statically and consumes where a Python
	 * integer is required is left unresolved (wildcard) by the inferred input signature, storing the result for
	 * {@link #getHasUnresolvedStaticallyReadAxes()}. Under an emitted signature, a wildcard axis is {@code None} at trace time; a static
	 * read consumed at a weight shape, a reshape target, or integer arithmetic then raises (or silently misbehaves through a
	 * {@code [:None]} slice). A dynamic read ({@code tf.shape(x)[i]}) is safe and does not disqualify. When no signature would be emitted
	 * (inference disabled or blocked), the property holds trivially and the result is {@code false}; when the function has no call-graph
	 * node, the result is left undetermined, mirroring the sibling safety checks. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/811.
	 *
	 * @param callGraph The call graph.
	 * @param builder The call-graph builder, whose pointer analysis resolves the reads and through which the engine names the TensorFlow
	 *        APIs a call invokes.
	 */
	public void computeUnresolvedStaticallyReadAxes(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder) {
		// Without an emitted signature there is no wildcard to break on: inference off is determinately safe.
		if (!this.getInferInputSignatures()) {
			this.hasUnresolvedStaticallyReadAxes = FALSE;
			return;
		}

		InferenceResult result;

		try {
			result = this.inferInputSignature();
		} catch (IllegalStateException _) {
			// The degenerate no-spec state throws: inference's contract expects tensor-parameter-gated callers, which the
			// measurement override (alwaysCheckStaticShapeReads) is not. Nothing can be emitted there, so it is the same
			// determinate pass as a blocked inference.
			LOG.info("No inferable signature for " + this + "; the statically-read-axis check passes determinately.");
			this.hasUnresolvedStaticallyReadAxes = FALSE;
			return;
		}

		// A blocked inference emits nothing either: determinately safe.
		if (!(result instanceof InferenceResult.Inferred)) {
			this.hasUnresolvedStaticallyReadAxes = FALSE;
			return;
		}

		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " statically reads an unresolved axis.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " statically reads an unresolved axis without a call graph node.");
			return;
		}

		// A function may have several call-graph nodes (context-sensitive copies, trampolines). Union the axis reads over all of them;
		// sampling a single node can miss a read at an imprecise context.
		StaticShapeReadAnalysis analysis = new StaticShapeReadAnalysis(callGraph, builder);
		Set<StaticShapeReadAnalysis.AxisRead> reads = new HashSet<>();
		Set<StaticShapeReadAnalysis.AxisRead> rankReads = new HashSet<>();

		for (CGNode node : nodes) {
			StaticShapeReadAnalysis.StaticShapeReads nodeReads = analysis.staticallyReadAxes(node, this.isMethod());
			reads.addAll(nodeReads.axisReads());
			rankReads.addAll(nodeReads.rankReads());
		}

		this.staticShapeReads = new StaticShapeReadAnalysis.StaticShapeReads(reads, rankReads);

		// An extent-sensitive read blocks on any non-concrete covered axis; a rank-sensitive-only read (`as_list`, `rank`/`ndims`,
		// `len`; #809) blocks only when the affected spec's rank itself is unknown (`shape=None`), which every such surface breaks on.
		boolean unresolved = reads.stream().anyMatch(this::isUnresolvedRead) || rankReads.stream().anyMatch(this::isRankUnresolvedRead);

		this.hasUnresolvedStaticallyReadAxes = unresolved;

		LOG.info(this + (unresolved ? " statically reads an axis its inferred signature leaves unresolved."
				: " statically reads no unresolved axis."));
	}

	/**
	 * True iff the given axis read is unresolved by the inferred signature: some read axis of some read parameter reduces to a non-concrete
	 * extent. Lost provenance widens to every spec-contributing parameter and lost coverage to every axis, so the check errs toward
	 * declining (the conservative default this precondition requires). A parameter without a spec entry was omitted from the signature (a
	 * defaulted, never-supplied parameter), so its axes come from its concrete default at trace time and are safe.
	 *
	 * @param read The axis read to resolve against the inferred signature.
	 * @return True iff the read consumes an axis the signature leaves unresolved.
	 */
	private boolean isUnresolvedRead(StaticShapeReadAnalysis.AxisRead read) {
		for (InputSignature.SpecEntry entry : this.affectedSpecEntries(read)) {
			// Deliberately still refuses a container outright, where the rank arm below attributes the read across the elements
			// instead. The two are asymmetric on purpose rather than by oversight. Relaxing a refusal is the direction that emits a
			// specification where one was withheld, so it wants a witness, and the rank arm has one: a container parameter whose
			// elements all answer the read, executed in both directions. No witness reaches this arm. A read is attributed to a
			// parameter rather than to a value derived from one, so an extent read on an unpacked element does not present here, and
			// three attempts to construct a case that does all resolved identically with the attribution removed. Whether this arm is
			// reachable at all is the open question; until someone answers it, refusing costs precision on a path nobody has
			// exhibited and risks nothing (#914).
			if (!(entry instanceof InputSignature.Single single))
				return true;

			List<Dimension<?>> dims = single.type().getDims();

			// Shape-⊤ renders `shape=None`: every axis is wild.
			if (dims == null)
				return true;

			if (read.axes() == null) {
				for (Dimension<?> dim : dims)
					if (!(dim instanceof NumericDim))
						return true;
			} else
				for (int axis : read.axes()) {
					int index = axis < 0 ? dims.size() + axis : axis;

					// An index beyond the spec's rank contributes no element at trace time (Python clamps a slice); a genuinely
					// out-of-range subscript raises regardless of the signature and is not this precondition's concern.
					if (index < 0 || index >= dims.size())
						continue;

					if (!(dims.get(index) instanceof NumericDim))
						return true;
				}
		}

		return false;
	}

	/**
	 * Adjudicates a supplied input signature that is strictly broader than the inferred one (issue 808). Every reachable caller conforms to
	 * the inferred signature, so narrowing to it preserves behavior, and the decorator is reconfigured ({@link PreconditionSuccess#P5}).
	 * The narrowing is declined in these cases, each leaving the supplied signature unchanged:
	 * <ul>
	 * <li>The signature is given by name rather than as a literal. The name may be shared with other decorators, and rewriting it for this
	 * function alone would split it ({@link PreconditionFailure#SUPPLIED_INPUT_SIGNATURE_SHARED_BY_NAME}).</li>
	 * <li>The function is part of an interface the program exports, or whether it is could not be determined
	 * ({@link PreconditionFailure#SUPPLIED_INPUT_SIGNATURE_EXPORTED}).</li>
	 * <li>The literal carries text the narrowed signature would drop, such as a spec's {@code name}, a comment, or a string
	 * ({@link PreconditionFailure#NARROWING_WOULD_DROP_SPEC_TEXT}).</li>
	 * <li>The narrowing changes a shape the function reads statically at trace time, so it changes the traced program
	 * ({@link PreconditionFailure#NARROWING_CHANGES_STATICALLY_READ_SHAPE}). The reads are those collected for the static-shape-read check
	 * (issue 811): a {@code .shape} or {@code get_shape()} read of a parameter flowing into a shape-consuming operation in the function
	 * itself. A read reached only through a callee, or consumed by plain Python code, is not seen.</li>
	 * </ul>
	 * A supplied dtype is never {@link DType#UNKNOWN} here: the supplied-signature parser declines to model any dtype it cannot read, so
	 * the narrowing never replaces a dtype that was never read, which could change how non-tensor arguments are cast. An assertion keeps
	 * that invariant explicit.
	 *
	 * @param supplied The supplied input signature.
	 * @param inferred The inferred input signature, which {@code supplied} is strictly broader than.
	 */
	private void adjudicateBroaderSuppliedSignature(InputSignature supplied, InputSignature inferred) {
		exprType suppliedNode = this.getHybridizationParameters().getSuppliedInputSignatureNode();

		if (!(suppliedNode instanceof org.python.pydev.parser.jython.ast.List || suppliedNode instanceof Tuple)) {
			this.addFailure(PreconditionFailure.SUPPLIED_INPUT_SIGNATURE_SHARED_BY_NAME,
					"This hybrid function's input signature is broader than its call sites require, but it is given by name and may be "
							+ "shared with other functions, so it is left unchanged.");
			return;
		}

		if (!FALSE.equals(this.exported)) {
			this.addFailure(PreconditionFailure.SUPPLIED_INPUT_SIGNATURE_EXPORTED, this.exported == null
					? "This hybrid function's input signature is broader than its call sites require, but whether the function is part of "
							+ "an exported interface could not be determined, so it is left unchanged."
					: "This hybrid function's input signature is broader than its call sites require, but the function is part of an "
							+ "interface the program exports, which fixes the signature for its consumers too, so it is left unchanged.");
			return;
		}

		if (this.narrowingWouldDropSpecText(suppliedNode)) {
			this.addFailure(PreconditionFailure.NARROWING_WOULD_DROP_SPEC_TEXT,
					"This hybrid function's input signature is broader than its call sites require, but it carries text the narrowed "
							+ "signature would drop (a spec argument such as a name, a comment, or a string), so it is left unchanged.");
			return;
		}

		assert supplied.entries().stream().flatMap(entry -> coveredTypes(entry).stream())
				.noneMatch(type -> type.getDType() == DType.UNKNOWN) : "The parser modeled a supplied dtype it could not read.";

		if (this.narrowingChangesStaticallyReadShape(supplied, inferred)) {
			this.addFailure(PreconditionFailure.NARROWING_CHANGES_STATICALLY_READ_SHAPE,
					"This hybrid function's input signature is broader than its call sites require, but narrowing it would change a shape "
							+ "the function reads while it is traced, so it is left unchanged.");
			return;
		}

		this.narrateReconfigurationConditions();
		this.addTransformation(RECONFIGURE);
		this.setPassingPrecondition(P5);
	}

	/**
	 * Narrates the conditions a hybrid function with a tensor parameter satisfies when its decorator is reconfigured (P4's add path or P5's
	 * narrowing), as every other passing precondition narrates its own: no primitive parameter, no Python side-effects, and no recursion
	 * (#1033). The tensor parameter is narrated where it is established.
	 */
	private void narrateReconfigurationConditions() {
		this.addInfo("This hybrid function likely does not have a primitive parameter.");
		this.addInfo("This hybrid function does not have Python side-effects.");
		this.addInfo("This hybrid function is not recursive.");
	}

	/**
	 * Reports a supplied input signature that is strictly tighter than the inferred one, or incomparable with it (issue 808). Some
	 * reachable call violates the supplied signature, so rewriting it would repair the program rather than refactor it, and the
	 * precondition {@link PreconditionFailure#SUPPLIED_INPUT_SIGNATURE_DISAGREES_WITH_CALLS} fails. Each disagreeing parameter gets a
	 * warning saying what the violating call does at runtime: a shape mismatch raises; a dtype mismatch raises for a tensor argument and is
	 * silently cast for a NumPy array, per the argument kinds {@link #computeArgumentKinds} found at the reachable call sites. A supplied
	 * signature declaring fewer parameters than the reachable calls pass disagrees with them too, since such a call raises. One declaring
	 * more, as when the inferred signature leaves out a defaulted parameter no call passes, cannot be compared parameter by parameter, and
	 * is left unchanged without failing this precondition.
	 *
	 * @param supplied The supplied input signature.
	 * @param inferred The inferred input signature.
	 */
	private void reportSuppliedSignatureDisagreement(InputSignature supplied, InputSignature inferred) {
		List<InputSignature.SpecEntry> suppliedEntries = supplied.entries();
		List<InputSignature.SpecEntry> inferredEntries = inferred.entries();

		List<Parameter> covered = this.getParameters().stream().filter(p -> !p.isSelf() && this.inferredSpecByParameter.containsKey(p))
				.toList();

		// A parameter the inferred signature covers beyond the supplied one is passed by every reachable call when it has no default, and
		// by some reachable call only when the call-site analysis says so. A tensor-typed parameter with a default is covered even when no
		// call passes it, and TensorFlow then fills in the default.
		assert covered.size() == inferredEntries.size() : "The inferred signature covers each parameter once, in declaration order.";

		boolean uncoveredArgumentPassed = suppliedEntries.size() < inferredEntries.size()
				&& covered.subList(suppliedEntries.size(), covered.size()).stream()
						.allMatch(p -> !p.hasDefault() || TRUE.equals(p.isSuppliedAtCallSite()));

		if (uncoveredArgumentPassed) {
			this.addWarning("This hybrid function's input signature declares " + suppliedEntries.size() + " parameters, but its "
					+ "reachable calls pass " + inferredEntries.size()
					+ "; a call passing an argument the signature does not declare raises at runtime.");
			this.addFailure(PreconditionFailure.SUPPLIED_INPUT_SIGNATURE_DISAGREES_WITH_CALLS,
					"This hybrid function's input signature disagrees with its reachable calls. It is left unchanged, since admitting those "
							+ "calls would repair the program rather than refactor it.");
			return;
		}

		if (suppliedEntries.size() != inferredEntries.size()) {
			// The inferred signature leaves out a defaulted parameter no reachable call passes (#787), or covers one a call may not pass,
			// so the two need not disagree: TensorFlow fills in the default and converts it against the supplied signature. They cannot be
			// compared parameter by parameter, so the signature is left unchanged without claiming that a call violates it.
			this.addWarning("This hybrid function's input signature declares " + suppliedEntries.size() + " parameters, but "
					+ inferredEntries.size() + " are inferred from its reachable calls, so the two cannot be compared parameter by "
					+ "parameter; the signature is left unchanged.");
			this.addFailure(PreconditionFailure.HAS_NO_PRIMITIVE_PARAMETERS,
					"Functions with no Python literal arguments may benefit from hybridization.");
			return;
		}

		for (int i = 0; i < suppliedEntries.size(); i++) {
			InputSignature.SpecEntry suppliedEntry = suppliedEntries.get(i);
			InputSignature.SpecEntry inferredEntry = inferredEntries.get(i);
			InputSignature.Relation relation = InputSignature.relate(suppliedEntry, inferredEntry);

			if (relation != InputSignature.Relation.SUPPLIED_TIGHTER && relation != InputSignature.Relation.INCOMPARABLE)
				continue;

			Parameter parameter = i < covered.size() ? covered.get(i) : null;
			String subject = parameter == null ? "Parameter " + (i + 1) : "Parameter `" + parameter.getName() + "`";

			if (!(suppliedEntry instanceof InputSignature.Single suppliedSingle
					&& inferredEntry instanceof InputSignature.Single inferredSingle)) {
				this.addWarning(subject + " is declared with a different structure than a reachable call passes; that call raises at "
						+ "runtime.");
				continue;
			}

			TensorType suppliedType = suppliedSingle.type();
			TensorType inferredType = inferredSingle.type();
			InputSignature.Relation shapeRelation = InputSignature.relateShape(suppliedType.getDims(), inferredType.getDims());
			InputSignature.Relation dtypeRelation = InputSignature.relateDType(suppliedType.getDType(), inferredType.getDType());

			if (shapeRelation == InputSignature.Relation.SUPPLIED_TIGHTER || shapeRelation == InputSignature.Relation.INCOMPARABLE)
				this.addWarning(subject + " is declared with shape " + describeShape(suppliedType.getDims())
						+ ", which the reachable calls' evidence does not fit; a call whose argument does not match it raises at runtime.");

			if (dtypeRelation == InputSignature.Relation.SUPPLIED_TIGHTER || dtypeRelation == InputSignature.Relation.INCOMPARABLE) {
				String declared = suppliedType.getDType().name().toLowerCase(Locale.ROOT);
				String passed = inferredType.getDType().name().toLowerCase(Locale.ROOT);
				Set<ArgumentKind> kinds = parameter == null || this.argumentKinds == null ? null : this.argumentKinds.get(parameter);

				if (kinds != null && kinds.equals(EnumSet.of(ArgumentKind.TENSOR)))
					this.addWarning(subject + " is declared with dtype " + declared + ", but a reachable call passes a tensor of dtype "
							+ passed + "; that call raises at runtime.");
				else if (kinds != null && kinds.equals(EnumSet.of(ArgumentKind.NUMPY)))
					this.addWarning(
							subject + " is declared with dtype " + declared + ", but a reachable call passes a NumPy array of dtype "
									+ passed + ", which TensorFlow silently casts to " + declared + ".");
				else
					this.addWarning(subject + " is declared with dtype " + declared + ", but a reachable call passes a value of dtype "
							+ passed + "; depending on the kind of value, that call raises at runtime or is silently cast to " + declared
							+ ".");
			}
		}

		this.addFailure(PreconditionFailure.SUPPLIED_INPUT_SIGNATURE_DISAGREES_WITH_CALLS,
				"This hybrid function's input signature disagrees with its reachable calls. It is left unchanged, since admitting those "
						+ "calls would repair the program rather than refactor it.");
	}

	/**
	 * Whether replacing the supplied literal would drop text the developer wrote (issue 808). The supplied-signature parser reads only each
	 * spec's shape and dtype, so a spec carrying anything else, most often a {@code name}, would lose it, and a name changes the traced
	 * placeholders and the function's structured input signature. A comment or a string inside the literal would be lost too. The literal's
	 * span is found by bracket matching that ignores strings, so a string there can also end it early; declining on any quote covers that.
	 *
	 * @param suppliedNode The supplied literal, a list or a tuple.
	 * @return True iff narrowing would drop developer text, or the literal's text cannot be read.
	 */
	private boolean narrowingWouldDropSpecText(exprType suppliedNode) {
		exprType[] elements = suppliedNode instanceof org.python.pydev.parser.jython.ast.List list ? list.elts
				: ((Tuple) suppliedNode).elts;

		if (elements != null)
			for (exprType element : elements) {
				if (!(element instanceof Call call) || call.args != null && call.args.length > 2 || call.starargs != null
						|| call.kwargs != null)
					return true;

				if (call.keywords != null)
					for (keywordType keyword : call.keywords)
						if (!(keyword.arg instanceof NameTok name) || !"shape".equals(name.id) && !"dtype".equals(name.id))
							return true;
			}

		try {
			IDocument doc = this.getContainingDocument();
			int[] span = literalSpan(doc, suppliedNode);

			if (span == null)
				return true;

			String text = doc.get(span[0], span[1] - span[0]);
			return text.indexOf('#') >= 0 || text.indexOf('"') >= 0 || text.indexOf('\'') >= 0;
		} catch (BadLocationException e) {
			LOG.warn("Can't read the supplied input signature of " + this + ".", e);
			return true;
		}
	}

	/**
	 * Renders a shape the way {@code tf.TensorSpec} spells it: {@code None} for an unknown rank, otherwise a tuple with {@code None} for
	 * each axis that is not a concrete extent.
	 *
	 * @param dims The dimensions, or {@code null} for an unknown rank.
	 * @return The rendered shape.
	 */
	private static String describeShape(List<Dimension<?>> dims) {
		if (dims == null)
			return "None";

		List<String> parts = dims.stream().map(dim -> dim instanceof NumericDim numeric ? String.valueOf(numeric.value()) : "None")
				.toList();

		return "(" + String.join(", ", parts) + (parts.size() == 1 ? ",)" : ")");
	}

	/**
	 * Whether narrowing the supplied input signature to the inferred one would change a shape this function reads statically at trace time
	 * (issue 808). Under a signature, a statically read axis is whatever the signature declares; narrowing changes the program the function
	 * traces wherever a read touches an axis, or a rank, on which the two signatures differ. Lost provenance widens to every parameter and
	 * lost coverage to every axis, and reads that were never collected count as a change, so the answer errs toward declining.
	 *
	 * @param supplied The supplied input signature.
	 * @param inferred The inferred input signature, which {@code supplied} is broader than.
	 * @return True iff some static read touches a position where the two signatures differ, or the reads are unknown.
	 */
	private boolean narrowingChangesStaticallyReadShape(InputSignature supplied, InputSignature inferred) {
		if (this.staticShapeReads == null)
			return true;

		// The positions a read's parameter ordinals name: the index of each named non-`self` parameter among those the inferred signature
		// covers, which is also the supplied signature's index for that parameter, since the two relate position by position.
		List<Parameter> covered = this.getParameters().stream().filter(p -> !p.isSelf() && this.inferredSpecByParameter.containsKey(p))
				.toList();
		List<Parameter> nonSelfParameters = this.getParameters().stream().filter(p -> !p.isSelf()).toList();

		List<InputSignature.SpecEntry> suppliedEntries = supplied.entries();
		List<InputSignature.SpecEntry> inferredEntries = inferred.entries();

		java.util.function.Function<StaticShapeReadAnalysis.AxisRead, List<Integer>> positions = read -> {
			if (read.parameterOrdinals() == null)
				return java.util.stream.IntStream.range(0, Math.min(suppliedEntries.size(), inferredEntries.size())).boxed().toList();

			List<Integer> ret = new ArrayList<>();

			for (int ordinal : read.parameterOrdinals())
				if (ordinal < nonSelfParameters.size()) {
					int position = covered.indexOf(nonSelfParameters.get(ordinal));

					if (position >= 0 && position < suppliedEntries.size() && position < inferredEntries.size())
						ret.add(position);
				}

			return ret;
		};

		for (StaticShapeReadAnalysis.AxisRead read : this.staticShapeReads.rankReads())
			for (int position : positions.apply(read))
				if (!sameRanks(suppliedEntries.get(position), inferredEntries.get(position)))
					return true;

		for (StaticShapeReadAnalysis.AxisRead read : this.staticShapeReads.axisReads())
			for (int position : positions.apply(read))
				if (!sameAxes(suppliedEntries.get(position), inferredEntries.get(position), read.axes()))
					return true;

		return false;
	}

	/**
	 * Whether two spec entries declare the same rank for every tensor they cover. Entries of different structure never do.
	 *
	 * @param a One entry.
	 * @param b The other entry.
	 * @return True iff the entries cover the same number of tensors and each pair has equal ranks (both unknown counts as equal).
	 */
	private static boolean sameRanks(InputSignature.SpecEntry a, InputSignature.SpecEntry b) {
		List<TensorType> as = coveredTypes(a);
		List<TensorType> bs = coveredTypes(b);

		if (a.getClass() != b.getClass() || as.size() != bs.size())
			return false;

		for (int i = 0; i < as.size(); i++) {
			List<Dimension<?>> ad = as.get(i).getDims();
			List<Dimension<?>> bd = bs.get(i).getDims();

			if (ad == null || bd == null ? ad != bd : ad.size() != bd.size())
				return false;
		}

		return true;
	}

	/**
	 * Whether two spec entries declare the same extent on the given axes of every tensor they cover, which requires the same ranks too.
	 *
	 * @param a One entry.
	 * @param b The other entry.
	 * @param axes The axes read, or {@code null} when coverage was lost and any axis may be read.
	 * @return True iff the entries agree on every read axis.
	 */
	private static boolean sameAxes(InputSignature.SpecEntry a, InputSignature.SpecEntry b, Set<Integer> axes) {
		if (!sameRanks(a, b))
			return false;

		List<TensorType> as = coveredTypes(a);
		List<TensorType> bs = coveredTypes(b);

		for (int i = 0; i < as.size(); i++) {
			List<Dimension<?>> ad = as.get(i).getDims();
			List<Dimension<?>> bd = bs.get(i).getDims();

			if (ad == null)
				continue; // Both unknown rank (sameRanks): no axis is declared by either.

			if (axes == null) {
				if (!ad.equals(bd))
					return false;
			} else
				for (int axis : axes) {
					int index = axis < 0 ? ad.size() + axis : axis;

					if (index >= 0 && index < ad.size() && !ad.get(index).equals(bd.get(index)))
						return false;
				}
		}

		return true;
	}

	/**
	 * True iff the given rank-sensitive-only read ({@code as_list}, {@code rank}/{@code ndims}, {@code len}; #809) is unresolved by the
	 * inferred signature: some affected spec entry has an unknown rank ({@code shape=None}), which every rank-reading surface breaks on. A
	 * known rank satisfies the read even when axes are dynamic ({@code [None, 3].as_list()} succeeds; {@code rank} is a trace-time
	 * integer), which is exactly the precision the split from {@link #isUnresolvedRead} buys. A container entry stays conservative.
	 *
	 * @param read The rank-sensitive read to resolve against the inferred signature.
	 * @return True iff the read consumes a rank the signature leaves unknown.
	 */
	private boolean isRankUnresolvedRead(StaticShapeReadAnalysis.AxisRead read) {
		for (InputSignature.SpecEntry entry : this.affectedSpecEntries(read))
			for (TensorType covered : coveredTypes(entry))
				if (covered.getDims() == null)
					return true;

		return false;
	}

	/**
	 * The tensor types a spec entry covers: the one type of a single-tensor entry, or every element type of a container's.
	 * <p>
	 * A read's provenance names a parameter rather than a position inside it, so a read against a container cannot be attributed to one
	 * element. Requiring every element to satisfy the read is what that unattributability licenses, and it is strictly weaker than the
	 * refusal it replaces: a container whose elements all answer the read resolves it, where before no container ever did, and one whose
	 * elements do not still blocks (#914).
	 *
	 * @param entry The spec entry to expand.
	 * @return Every tensor type the entry covers.
	 */
	private static List<TensorType> coveredTypes(InputSignature.SpecEntry entry) {
		return entry instanceof InputSignature.Single single ? List.of(single.type()) : ((InputSignature.Sequence) entry).elementTypes();
	}

	/**
	 * The inferred-spec entries a read's provenance touches: every entry when provenance was lost ({@code null} ordinals), otherwise the
	 * entries of the named non-{@code self} parameters. A parameter without a spec entry was omitted from the signature (a defaulted,
	 * never-supplied parameter), so its axes come from its concrete default at trace time and contribute nothing.
	 *
	 * @param read The read whose affected entries to collect.
	 * @return The spec entries the read may constrain.
	 */
	private List<InputSignature.SpecEntry> affectedSpecEntries(StaticShapeReadAnalysis.AxisRead read) {
		List<InputSignature.SpecEntry> entries = new ArrayList<>();

		if (read.parameterOrdinals() == null)
			entries.addAll(this.inferredSpecByParameter.values());
		else {
			List<Parameter> nonSelfParameters = this.getParameters().stream().filter(p -> !p.isSelf()).toList();

			for (int ordinal : read.parameterOrdinals())
				if (ordinal < nonSelfParameters.size()) {
					InputSignature.SpecEntry entry = this.inferredSpecByParameter.get(nonSelfParameters.get(ordinal));

					if (entry != null)
						entries.add(entry);
				}
		}

		return entries;
	}

	/**
	 * True iff the inferred input signature leaves a statically-read parameter axis unresolved, {@code null} if undetermined.
	 *
	 * @return True iff a statically-read axis is unresolved, null if undetermined.
	 */
	public Boolean getHasUnresolvedStaticallyReadAxes() {
		return this.hasUnresolvedStaticallyReadAxes;
	}

	/**
	 * Computes whether this {@link Function}'s body snapshots a model's variable collection before the model's first invocation, directly
	 * in the body or transitively through a callee, and feeds the snapshot to an optimizer or gradient computation, storing the result for
	 * {@link #getHasStaleVariableReads()}. The hazard is trace-time only (the snapshot is silently empty eagerly), so the check is what
	 * keeps the refactoring from introducing it; reading the collection after the forward pass never fires. When the function has no
	 * call-graph node, the result is left undetermined, mirroring the sibling safety checks. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/822 and, for the transitive invocation scan,
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/861.
	 *
	 * @param callGraph The call graph.
	 * @param pointerAnalysis The pointer analysis.
	 */
	public void computeStaleVariableReads(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " snapshots stale variables.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " snapshots stale variables without a call graph node.");
			return;
		}

		boolean stale = new StaleVariableReadAnalysis(callGraph, pointerAnalysis).hasStaleVariableRead(nodes);

		this.hasStaleVariableReads = stale;

		LOG.info(this + (stale ? " snapshots a model's variables before its first call." : " snapshots no stale variables."));
	}

	/**
	 * True iff this {@link Function}'s body feeds a pre-build variable-collection snapshot to an optimizer or gradient computation,
	 * {@code null} if undetermined.
	 *
	 * @return True iff a stale variable snapshot reaches a consumer, null if undetermined.
	 */
	public Boolean getHasStaleVariableReads() {
		return this.hasStaleVariableReads;
	}

	/**
	 * Computes whether this {@link Function}'s body iterates a parameter-derived, tensor-typed value, directly or through a builtin that
	 * iterates it, storing the result for {@link #getHasTensorParameterIteration()}, whether it stores into one by subscript, storing that
	 * for {@link #getHasTensorParameterItemAssignment()}, and whether it passes one to {@code tf.constant}, storing that for
	 * {@link #getHasTensorParameterConstant()}. Eagerly all three work; under tracing the parameter is symbolic, and iterating it,
	 * assigning into it, or giving it to {@code tf.constant} raises, so the conversion must be declined (issue 830, the shield the barren
	 * verdict accidentally provided at earlier Ariadne versions; issues 1098 and 1169). It also computes whether the body appends to a
	 * Python list in a loop AutoGraph stages as a {@code tf.while_loop} and reads the list after the loop, storing that for
	 * {@link #getReadsListAppendedInTensorLoop()}: under tracing the appended tensors stay in the loop's graph (issue 1350). When the
	 * function has no call-graph node, the results are left undetermined, mirroring the sibling safety checks. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/830,
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1098,
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1169 and
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1350.
	 *
	 * @param callGraph The call graph, holding the function's nodes.
	 * @param builder The call-graph builder, used to resolve the builtin a tensor is passed to and the iterated value's producer for the
	 *        {@code tf.range} exemption, and which the engine asks to name the TensorFlow API a call invokes.
	 * @param tensorTypeAnalysis The tensor-type analysis, whose typing gates the iterated value.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their producing-library origins, which tell a NumPy array a loop
	 *        iterates in Python from a tensor.
	 */
	public void computeTensorParameterIteration(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder,
			TensorTypeAnalysis tensorTypeAnalysis, Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " iterates a tensor parameter.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " iterates a tensor parameter without a call graph node.");
			return;
		}

		TensorIterationAnalysis analysis = new TensorIterationAnalysis(builder, tensorTypeAnalysis, tensorTypedKeys);
		boolean iterates = nodes.stream().anyMatch(node -> analysis.iteratesTensorParameter(node, this.isMethod()));
		boolean assigns = nodes.stream().anyMatch(node -> analysis.assignsIntoTensorParameter(node, this.isMethod()));
		boolean constant = nodes.stream().anyMatch(node -> analysis.passesTensorParameterToConstant(node, this.isMethod()));
		boolean listRead = nodes.stream().anyMatch(analysis::readsListAppendedInTensorLoop);

		this.hasTensorParameterIteration = iterates;
		this.hasTensorParameterItemAssignment = assigns;
		this.hasTensorParameterConstant = constant;
		this.readsListAppendedInTensorLoop = listRead;

		LOG.info(this + (iterates ? " iterates a tensor parameter." : " iterates no tensor parameter."));
		LOG.info(this + (assigns ? " assigns into a tensor parameter by index." : " assigns into no tensor parameter by index."));
		LOG.info(this + (constant ? " passes a tensor parameter to tf.constant." : " passes no tensor parameter to tf.constant."));
		LOG.info(this + (listRead ? " reads a list appended to in a loop over a tensor after the loop."
				: " reads no list appended to in a loop over a tensor after the loop."));
	}

	/**
	 * True iff this {@link Function}'s body iterates a parameter-derived, tensor-typed value, {@code null} if undetermined.
	 *
	 * @return True iff a tensor parameter is iterated, null if undetermined.
	 */
	/**
	 * True iff this {@link Function} declares a rest-keyword ({@code **kwargs}) parameter, which is what makes an {@code input_signature}
	 * unwritable for it (#902).
	 *
	 * @return True iff a {@code **kwargs} parameter is declared.
	 */
	public boolean hasVariableKeywordParameter() {
		return this.variableKeywordParameter;
	}

	/**
	 * True iff this {@link Function} declares a rest-keyword ({@code **kwargs}) parameter that a keyword argument may reach, so that an
	 * {@code input_signature} would make a call raise that succeeds today (#1397). Ignorance counts as reaching it: only call sites all
	 * examined and none passing such a keyword clear it.
	 *
	 * @return True iff a {@code **kwargs} parameter is declared and a keyword argument may reach it.
	 * @see #inferKeywordReachingVariableKeywordParameter(CallGraph)
	 */
	public boolean mayReceiveVariableKeywordArgument() {
		return this.hasVariableKeywordParameter() && !FALSE.equals(this.keywordReachesVariableKeywordParameter);
	}

	/**
	 * True iff this {@link Function} takes no arguments from its callers: it declares no parameter other than a method's receiver, and no
	 * rest-positional or rest-keyword one. Such a function is traced once (per receiver) and its graph reused on every call, so its tensors
	 * are captured rather than passed (#1329).
	 *
	 * @return True iff this function declares no parameter a caller binds.
	 */
	public boolean takesNoArguments() {
		return this.getParameters().size() == (this.isMethod() ? 1 : 0) && !this.variablePositionalParameter
				&& !this.hasVariableKeywordParameter();
	}

	public Boolean getHasTensorParameterIteration() {
		return this.hasTensorParameterIteration;
	}

	/**
	 * True iff this {@link Function}'s body stores into a parameter-derived, tensor-typed value by subscript, {@code null} if undetermined.
	 *
	 * @return True iff a tensor parameter is assigned into by index, null if undetermined.
	 */
	public Boolean getHasTensorParameterItemAssignment() {
		return this.hasTensorParameterItemAssignment;
	}

	/**
	 * True iff this {@link Function}'s body passes a parameter-derived, tensor-typed value as {@code tf.constant}'s {@code value},
	 * {@code null} if undetermined.
	 *
	 * @return True iff a tensor parameter reaches {@code tf.constant}, null if undetermined.
	 */
	public Boolean getHasTensorParameterConstant() {
		return this.hasTensorParameterConstant;
	}

	/**
	 * True iff this {@link Function}'s body appends to a Python list in a loop AutoGraph stages as a {@code tf.while_loop}, and reads the
	 * list after the loop, {@code null} if undetermined.
	 *
	 * @return True iff a list appended to in a loop over a tensor is read after the loop, null if undetermined.
	 */
	public Boolean getReadsListAppendedInTensorLoop() {
		return this.readsListAppendedInTensorLoop;
	}

	/**
	 * Computes this {@link Function}'s expected-failure nodes ({@link ExpectedFailureContextAnalysis}), the ones reached only from call
	 * sites the developer has declared must fail, whose evidence the signature reduction then leaves out (#888). Must run before
	 * {@link #inferTensorParameters}, which is where the per-node evidence is read. Excluding every node is treated as excluding none, so
	 * the change stays confined to what is emitted rather than to which precondition passes. For an eager function, the nodes reached only
	 * from guarded calls, inside an expected-failure guard or a {@code try} statement's body, are recorded with their guards whatever is
	 * excluded, since its conversion is checked against them with inference on or off (#1014).
	 *
	 * @param callGraph The call graph, walked in the caller direction.
	 * @param pointerAnalysis The pointer analysis, used to resolve each guard call's member name.
	 * @param modules The modules whose {@code try} statements are read, by the absolute path of their file.
	 */
	public void computeExpectedFailureNodes(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<String, ExceptionHandlerAnalysis> modules) {
		// The exclusion is read only by the signature reduction, and the guards otherwise only by the conversion of an eager function
		// (#1014), so with inference off a hybrid function has nothing for the walk to affect, and it is pure cost. Gating here rather than
		// at the call site keeps that invariant next to the code that relies on it.
		boolean eager = !TRUE.equals(this.isHybrid());

		if (!this.getInferInputSignatures() && !eager)
			return;

		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			LOG.warn("Can't determine expected-failure call sites for " + this + ".", e);
			return;
		}

		if (nodes.isEmpty())
			return;

		ExpectedFailureContextAnalysis analysis = new ExpectedFailureContextAnalysis(callGraph, pointerAnalysis, modules);
		Set<CGNode> guarded = analysis.guardedOnlyNodes(nodes);

		// A call inside a `try` statement's body is guarded too, but only the conversion reads it (#1014), and it does not set evidence
		// aside: a handler declares nothing about whether the call raises.
		Set<CGNode> handled = eager ? analysis.guardedOnlyNodes(nodes, true) : guarded;

		if (eager)
			this.bodyHandlerChange = bodyHandlerChange(nodes, analysis, callGraph);

		if (handled.isEmpty())
			return;

		LOG.info(this + " has " + handled.size() + " node(s) reached only from guarded call sites, " + guarded.size()
				+ " from expected-failure ones.");
		this.callGuards = analysis.guardsOf(handled);
		this.guardedArgumentKinds = this.guardedArguments(handled, pointerAnalysis);

		if (!this.getInferInputSignatures() || guarded.isEmpty())
			return;

		if (guarded.size() == nodes.size()) {
			LOG.info("Every call site of " + this + " is an expected failure; excluding none.");
			return;
		}

		this.expectedFailureNodes = guarded;
	}

	/**
	 * What each of {@code nodes} is passed for each parameter, by the objects the parameter's points-to set holds there (#1005).
	 *
	 * @param nodes Call-graph nodes of this {@link Function}.
	 * @param pointerAnalysis The pointer analysis, for the parameters' points-to sets.
	 * @return For each node, each parameter's {@link GuardedArgument} by declaration index.
	 */
	private Map<CGNode, Map<Integer, GuardedArgument>> guardedArguments(Set<CGNode> nodes, PointerAnalysis<InstanceKey> pointerAnalysis) {
		Map<CGNode, Map<Integer, GuardedArgument>> ret = new HashMap<>();

		for (CGNode node : nodes) {
			IR ir = node.getIR();
			Map<Integer, GuardedArgument> kinds = new HashMap<>();

			if (ir != null)
				for (Parameter param : this.getParameters()) {
					// The first parameter of the node is the function object itself, so declaration index i is parameter i + 1.
					int position = param.getIndex() + 1;

					if (param.isSelf() || position >= ir.getNumberOfParameters())
						continue;

					PointerKey key = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, ir.getParameter(position));
					kinds.put(param.getIndex(), guardedArgument(pointerAnalysis.getPointsToSet(key)));
				}

			ret.put(node, kinds);
		}

		return ret;
	}

	/**
	 * Classifies the objects a parameter may hold. A container of either kind outranks the rest, since TensorFlow converts it rather than
	 * rejecting it outright; otherwise the argument is {@link GuardedArgument#TENSORS} only when every object is a TensorFlow tensor.
	 *
	 * @param objects The parameter's points-to set.
	 * @return The kind of argument.
	 */
	private static GuardedArgument guardedArgument(Iterable<InstanceKey> objects) {
		boolean any = false;
		boolean sequence = false;
		boolean onlyTensors = true;

		for (InstanceKey object : objects) {
			any = true;
			IClass type = object.concreteType();
			TypeReference reference = type == null ? null : type.getReference();

			if (reference != null && Util.isContainerType(reference) && !Util.isSequenceType(reference))
				return GuardedArgument.NON_SEQUENCE_CONTAINER;

			if (reference != null && Util.isSequenceType(reference))
				sequence = true;

			if (reference == null || !reference.getName().toString().startsWith(TENSORFLOW_TYPE_NAME_PREFIX))
				onlyTensors = false;
		}

		if (sequence)
			return GuardedArgument.SEQUENCE;

		return any && onlyTensors ? GuardedArgument.TENSORS : GuardedArgument.OTHER;
	}

	/**
	 * This {@link Function}'s call-graph nodes reached only from expected-failure call sites, whose evidence the signature reduction leaves
	 * out.
	 *
	 * @return The excluded nodes; empty when none is excluded.
	 */
	Set<CGNode> getExpectedFailureNodes() {
		return this.expectedFailureNodes;
	}

	/**
	 * Computes whether some call site of this {@link Function} passes a Keras symbolic tensor ({@link KerasSymbolicArgumentAnalysis}),
	 * storing the result for {@link #getHasKerasSymbolicArguments()}. {@code tf.function} refuses a {@code KerasTensor} outright, so
	 * decorating such a function raises a {@code TypeError} on the first call, before anything is traced, and the conversion must be
	 * declined. When the function has no call-graph node, the result is left undetermined, mirroring the sibling safety checks. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/887 and
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1097.
	 *
	 * @param callGraph The call graph, used to find this function's nodes.
	 * @param pointerAnalysis The pointer analysis, used to resolve each parameter's pointer key.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their origins (see {@link Util#computeTensorTypedOrigins}), whose
	 *        {@link TensorOrigin#KERAS_SYMBOLIC} origin marks a symbolic value.
	 */
	public void computeKerasSymbolicArguments(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " is passed a Keras symbolic tensor.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " is passed a Keras symbolic tensor without a call graph node.");
			return;
		}

		this.hasKerasSymbolicArguments = new KerasSymbolicArgumentAnalysis(pointerAnalysis, tensorTypedKeys)
				.hasKerasSymbolicArgument(nodes);

		LOG.info(this + " passed a Keras symbolic tensor: " + this.hasKerasSymbolicArguments + ".");
	}

	/**
	 * True iff some call site of this {@link Function} passes a Keras symbolic tensor, {@code null} if undetermined.
	 *
	 * @return True iff a call site passes a {@code KerasTensor}, null if undetermined.
	 */
	public Boolean getHasKerasSymbolicArguments() {
		return this.hasKerasSymbolicArguments;
	}

	/**
	 * Warns, with {@link Information#SET_ARGUMENT}, when a caller passes this hybrid {@link Function} a set, directly or inside a list,
	 * tuple, or dictionary. {@code tf.function} can't build a trace key for a set, so every such call raises whatever the set holds. The
	 * function is then never de-hybridized ({@link #convertToEagerUnlessSignatureSupplied}), since removing its decorator would make a call
	 * that raises run instead. Nothing is reported when the function has no call-graph node or a caller can't be examined. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1184.
	 *
	 * @param callGraph The call graph, walked in the caller direction for the arguments.
	 * @param builder The call-graph builder, whose pointer analysis resolves the arguments and their elements.
	 */
	public void checkSetArguments(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			LOG.warn("Can't determine whether " + this + " is passed a set.", e);
			return;
		}

		if (nodes.isEmpty())
			return;

		this.hasSetArguments = new UncrossableBoundaryValueAnalysis(builder).passesSet(nodes, callGraph);

		if (TRUE.equals(this.hasSetArguments))
			this.addWarning(SET_ARGUMENT, "A caller passes this hybrid function a set, which tf.function can't build a trace key for, so "
					+ "each such call raises a TypeError.");
	}

	/**
	 * True iff a caller passes this hybrid {@link Function} a set, {@code null} if undetermined or not checked. Set by
	 * {@link #checkSetArguments}; a function it is true of is never de-hybridized (issue 1184).
	 */
	private Boolean hasSetArguments;

	/**
	 * Computes whether a value crossing this {@link Function}'s {@code tf.function} boundary does not cross it unchanged
	 * ({@link UncrossableBoundaryValueAnalysis}), storing the result for {@link #getHasUncrossableBoundaryValues()}. A determinate
	 * {@code TRUE} from either side, the returns or the call sites, decides it; otherwise ignorance on either side leaves it undetermined.
	 * When the function has no call-graph node, the result is left undetermined, mirroring the sibling safety checks. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1075.
	 * <p>
	 * The same nodes also decide whether the function may return a Python primitive and whether a caller uses its result, stored for
	 * {@link #getReturnsPrimitive()} and {@link #getHasUsedResults()} (issue 1117), and whether it may return a {@code tf.TensorShape},
	 * stored for {@link #getReturnsTensorShape()} (issue 1293).
	 *
	 * @param callGraph The call graph, walked in the caller direction for the arguments.
	 * @param builder The call-graph builder, whose pointer analysis and object catalogs resolve the values and their elements.
	 */
	public void computeUncrossableBoundaryValues(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " has uncrossable boundary values.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " has uncrossable boundary values without a call graph node.");
			return;
		}

		UncrossableBoundaryValueAnalysis analysis = new UncrossableBoundaryValueAnalysis(builder);
		Boolean returns = analysis.returnsUncrossableValue(nodes);
		Boolean arguments = analysis.passesUncrossableArgument(nodes, callGraph);

		if (Boolean.TRUE.equals(returns) || Boolean.TRUE.equals(arguments))
			this.hasUncrossableBoundaryValues = Boolean.TRUE;
		else if (returns != null && arguments != null)
			this.hasUncrossableBoundaryValues = Boolean.FALSE;

		LOG.info(this + " has uncrossable boundary values: " + this.hasUncrossableBoundaryValues + ".");

		this.returnsPrimitive = analysis.returnsPrimitive(nodes);
		this.hasUsedResults = UncrossableBoundaryValueAnalysis.usesResult(nodes, callGraph);
		LOG.info(this + " returns a Python primitive: " + this.returnsPrimitive + "; a caller uses its result: " + this.hasUsedResults
				+ ".");

		this.returnsTensorShape = analysis.returnsTensorShape(nodes);
		LOG.info(this + " returns a tensor shape: " + this.returnsTensorShape + ".");
	}

	/**
	 * True iff a value crossing this {@link Function}'s {@code tf.function} boundary does not cross it unchanged, {@code null} if
	 * undetermined (issue 1075).
	 *
	 * @return True iff this function returns a variable or tensor array, or is passed a tensor spec or a set, null if undetermined.
	 */
	public Boolean getHasUncrossableBoundaryValues() {
		return this.hasUncrossableBoundaryValues;
	}

	/**
	 * True iff this {@link Function} may return a Python primitive, {@code null} if undetermined (issue 1117).
	 *
	 * @return True iff this function may return an {@code int}, {@code float}, {@code str}, or {@code bool} constant, null if undetermined.
	 */
	public Boolean getReturnsPrimitive() {
		return this.returnsPrimitive;
	}

	/**
	 * True iff some call site of this {@link Function} uses its result, {@code null} if undetermined (issue 1117). A function whose every
	 * call discards its result has no caller the return type can matter to.
	 *
	 * @return True iff some call site's result has a use, false if no call site's does, null if undetermined.
	 */
	public Boolean getHasUsedResults() {
		return this.hasUsedResults;
	}

	/**
	 * True iff this {@link Function} may return a {@code tf.TensorShape}, {@code null} if undetermined (issue 1293).
	 *
	 * @return True iff this function may return a tensor shape, alone or inside a list, tuple, or dictionary, null if undetermined.
	 */
	public Boolean getReturnsTensorShape() {
		return this.returnsTensorShape;
	}

	/**
	 * Computes whether this {@link Function}'s body, or code it calls, calls {@code tf.reshape} with a shape operand that may be rank 0
	 * ({@link ScalarShapeReshapeAnalysis}), storing the result for {@link #getReshapesWithScalarShape()}. When the function has no
	 * call-graph node, the result is left undetermined, mirroring {@link #computeEagerOnlyCalls(CallGraph, PointerAnalysis, Map)}.
	 *
	 * @param callGraph The call graph, holding the function's nodes.
	 * @param builder The call-graph builder, which the engine asks for the APIs a call invokes and for a shape operand's values.
	 * @param tensorTypeAnalysis The solved tensor-type analysis, which gives a tensor shape operand's rank.
	 */
	public void computeReshapesWithScalarShape(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder,
			TensorTypeAnalysis tensorTypeAnalysis) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " reshapes with a scalar shape.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " reshapes with a scalar shape without a call graph node.");
			return;
		}

		// A function may have several call-graph nodes; it reshapes with a scalar shape if any of them does.
		ScalarShapeReshapeAnalysis analysis = new ScalarShapeReshapeAnalysis(callGraph, builder, tensorTypeAnalysis);
		this.reshapesWithScalarShape = nodes.stream().anyMatch(analysis::reshapesWithScalarShape);

		LOG.info(this + (this.reshapesWithScalarShape ? " reshapes with a scalar shape." : " reshapes with no scalar shape."));
	}

	/**
	 * True iff this {@link Function}'s body, or code it calls, calls {@code tf.reshape} with a shape operand that may be rank 0,
	 * {@code null} if undetermined.
	 *
	 * @return True iff a reshape by a shape that may be a scalar is reachable from this function; null if undetermined.
	 */
	public Boolean getReshapesWithScalarShape() {
		return this.reshapesWithScalarShape;
	}

	/**
	 * Computes whether a shape known only as a tensor value crosses this {@link Function}'s boundary ({@link ShapeValueBoundaryAnalysis}),
	 * storing the result for {@link #getPassesShapeValueAcrossBoundary()}. A determinate {@code TRUE} from any of the function's nodes
	 * decides it; otherwise a node without an IR leaves it undetermined. When the function has no call-graph node, the result is left
	 * undetermined, mirroring the sibling safety checks.
	 *
	 * @param callGraph The call graph, holding the function's nodes.
	 * @param builder The call-graph builder, which the engine asks to name the TensorFlow APIs a call invokes.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their producing-library origins (see
	 *        {@link Util#computeTensorTypedOrigins}), which tell a shape value combined with data apart from one combined with constants.
	 */
	public void computeShapeValueAcrossBoundary(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " passes a shape value across its boundary.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " passes a shape value across its boundary without a call graph node.");
			return;
		}

		ShapeValueBoundaryAnalysis analysis = new ShapeValueBoundaryAnalysis(builder, tensorTypedKeys);
		Boolean ret = Boolean.FALSE;

		for (CGNode node : nodes) {
			Boolean passes = analysis.passesShapeValue(node, this.isMethod(),
					this.pythonScalarParameterSlots(node, nodes, callGraph, builder));

			if (Boolean.TRUE.equals(passes)) {
				ret = Boolean.TRUE;
				break;
			}

			if (passes == null)
				ret = null;
		}

		this.passesShapeValueAcrossBoundary = ret;
		LOG.info(this + " passes a shape value across its boundary: " + ret + ".");
	}

	/**
	 * True iff a shape known only as a tensor value crosses this {@link Function}'s boundary, {@code null} if undetermined.
	 *
	 * @return True iff a parameter's value gives a returned result's static dimensions, or a returned value derives from a dynamic shape
	 *         op; null if undetermined.
	 */
	public Boolean getPassesShapeValueAcrossBoundary() {
		return this.passesShapeValueAcrossBoundary;
	}

	/**
	 * The parameter slots of {@code node} that only Python scalars reach, much as {@link #inferPrimitiveParameters} classifies them: the
	 * parameter's points-to set is non-empty and every value in it is a primitive ({@link #isPrimitiveValue(InstanceKey, boolean)},
	 * booleans counted), its argument is aligned at every call site ({@link #isArgumentAlignedAtEveryCallSite}), and no call site passes it
	 * an argument with no abstract value ({@link #isArgumentKnownAtEveryCallSite}), so that the points-to set holds every value it
	 * receives. A tensor parameter, and one whose points-to set is empty, are not among them. Unlike {@link #inferPrimitiveParameters},
	 * which a value the analysis does not see (wala/ML#1339) leaves free to call a parameter primitive, a slot that may take such a value
	 * is not among them either, since its points-to set then does not hold every value it receives.
	 *
	 * @param node The call-graph node whose parameters are examined.
	 * @param nodes Every call-graph node of this {@link Function}, whose callers are examined.
	 * @param callGraph The call graph.
	 * @param builder The call-graph builder, holding the pointer analysis.
	 * @return The IR parameter slots, past the receiver of a method, that only Python scalars reach.
	 */
	private Set<Integer> pythonScalarParameterSlots(CGNode node, Set<CGNode> nodes, CallGraph callGraph,
			PythonSSAPropagationCallGraphBuilder builder) {
		PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
		Set<Integer> ret = new HashSet<>();
		IR ir = node.getIR();

		if (ir == null)
			return ret;

		for (int paramInx = this.isMethod() ? 2 : 1; paramInx < ir.getNumberOfParameters(); paramInx++) {
			PointerKey pointerKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, ir.getParameter(paramInx));
			OrdinalSet<InstanceKey> pointsToSet = pointerAnalysis.getPointsToSet(pointerKey);

			boolean allInstancesArePrimitive = !pointsToSet.isEmpty();

			for (InstanceKey instanceKey : pointsToSet)
				allInstancesArePrimitive &= isPrimitiveValue(instanceKey, false);

			if (allInstancesArePrimitive && this.isArgumentAlignedAtEveryCallSite(paramInx, nodes, callGraph)
					&& this.isArgumentKnownAtEveryCallSite(paramInx, nodes, callGraph, builder))
				ret.add(paramInx);
		}

		return ret;
	}

	/**
	 * Returns true iff every call site of this {@link Function} passes the parameter at the given IR parameter index an argument whose
	 * values are all known, or doesn't pass it, leaving its default
	 * ({@link #isArgumentKnownAtEveryCallSite(Set, int, String, CallGraph, PythonSSAPropagationCallGraphBuilder, Set)}). Assumes
	 * {@link #isArgumentAlignedAtEveryCallSite} holds, so that no starred argument precedes the parameter's slot.
	 *
	 * @param irParamIndex The IR parameter index.
	 * @param nodes The {@link CGNode}s representing this {@link Function}.
	 * @param callGraph The call graph.
	 * @param builder The call-graph builder, which the engine asks how each call binds this function's parameters.
	 * @return True iff no call site passes the parameter an argument a value with no abstract object may reach, and there is at least one.
	 */
	private boolean isArgumentKnownAtEveryCallSite(int irParamIndex, Set<CGNode> nodes, CallGraph callGraph,
			PythonSSAPropagationCallGraphBuilder builder) {
		return isArgumentKnownAtEveryCallSite(nodes, irParamIndex, this.getParameters().get(irParamIndex - 1).getName(), callGraph, builder,
				new HashSet<>());
	}

	/**
	 * Returns true iff every call site of the given call-graph nodes passes the parameter at the given IR parameter index an argument whose
	 * values are all known ({@link #isValueKnown}), or doesn't pass it, leaving its default. A node's points-to set for a parameter is the
	 * union of the arguments its calling contexts pass, so an argument with no abstract value, such as a tensor the engine doesn't model,
	 * adds nothing to it, and the parameter may then look as though only Python scalars reach it. A caller that isn't program code, such as
	 * the trampoline through which an instance method is called, and a call whose binding of the callee the engine doesn't report
	 * ({@link CallTargets#parameterBoundTargets}), are undetermined, so a method called through a trampoline never passes.
	 *
	 * @param nodes The callee's call-graph nodes.
	 * @param irParamIndex The IR parameter index.
	 * @param name The parameter's name, by which a keyword argument passes it, or {@code null} if unknown, in which case a call passing any
	 *        keyword argument is undetermined.
	 * @param callGraph The call graph.
	 * @param builder The call-graph builder, which the engine asks how each call binds the callee's parameters.
	 * @param seen The (node, value number) pairs already being examined, which cut a cycle through recursive calls or a loop's phi.
	 * @return True iff no call site passes the parameter an argument a value with no abstract object may reach, and there is at least one.
	 */
	private static boolean isArgumentKnownAtEveryCallSite(Set<CGNode> nodes, int irParamIndex, String name, CallGraph callGraph,
			PythonSSAPropagationCallGraphBuilder builder, Set<Pair<CGNode, Integer>> seen) {
		boolean sawCallSite = false;

		for (CGNode node : nodes)
			for (CGNode predecessor : Iterator2Iterable.make(callGraph.getPredNodes(node))) {
				IR ir = predecessor.getIR();

				if (ir == null || !CallTargets.isProgramCode(predecessor))
					return false;

				for (CallSiteReference site : Iterator2Iterable.make(callGraph.getPossibleSites(predecessor, node)))
					for (SSAAbstractInvokeInstruction instruction : ir.getCalls(site)) {
						if (!(instruction instanceof PythonInvokeInstruction invoke))
							return false;

						Boolean bound = CallTargets.parameterBoundTargets(builder, predecessor, invoke).get(node);

						if (bound == null)
							return false;

						sawCallSite = true;

						// Positional arguments start at use 1, past the callee, and shift by one past a bound receiver.
						int position = irParamIndex - (bound ? 1 : 0);
						int argument;

						if (name != null && invoke.getKeywords().contains(name))
							argument = invoke.getUse(name);
						else if (name == null && !invoke.getKeywords().isEmpty())
							return false; // A keyword may pass it, and which one is unknown.
						else if (position >= 1 && position < invoke.getNumberOfPositionalParameters())
							argument = invoke.getUse(position);
						else
							continue; // Not passed: the parameter takes its default.

						if (!isValueKnown(predecessor, argument, callGraph, builder, seen))
							return false;
					}
			}

		return sawCallSite;
	}

	/**
	 * Returns true iff no value with no abstract object may reach the given value of the given node: its points-to set is non-empty and,
	 * since an empty set disappears once merged with a non-empty one, so is that of each operand of a phi defining it, and, if it is one of
	 * the node's parameters, of every argument passed for it
	 * ({@link #isArgumentKnownAtEveryCallSite(Set, int, String, CallGraph, PythonSSAPropagationCallGraphBuilder, Set)}), and, if it is a
	 * call's result, of every value each target with an IR returns, since a callee's returns merge as a phi's operands do. A target with no
	 * IR is taken as the result's points-to set shows it. A value read from a container or an attribute, whose stores this doesn't follow,
	 * is taken as its points-to set shows it too.
	 *
	 * @param node The call-graph node holding the value.
	 * @param value The value number.
	 * @param callGraph The call graph.
	 * @param builder The call-graph builder, holding the pointer analysis.
	 * @param seen The (node, value number) pairs already being examined; one seen again is left to the other paths reaching it.
	 * @return True iff no value with no abstract object may reach {@code value}.
	 */
	private static boolean isValueKnown(CGNode node, int value, CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder,
			Set<Pair<CGNode, Integer>> seen) {
		// TODO: A value read from a container or an attribute isn't followed to the values stored in it. Once the engine gives an integer
		// subscript of a
		// tensor an abstract object (https://github.com/wala/ML/issues/1225), no value it models has an empty points-to set to merge away.
		if (!seen.add(Pair.make(node, value)))
			return true;

		PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

		if (pointerAnalysis.getPointsToSet(pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, value)).isEmpty())
			return false;

		IR ir = node.getIR();

		if (ir == null)
			return false;

		if (node.getDU().getDef(value) instanceof SSAPhiInstruction phi) {
			for (int i = 0; i < phi.getNumberOfUses(); i++)
				if (phi.getUse(i) < 0 || !isValueKnown(node, phi.getUse(i), callGraph, builder, seen))
					return false;

			return true;
		}

		if (node.getDU().getDef(value) instanceof SSAAbstractInvokeInstruction invoke && invoke.hasDef() && invoke.getDef() == value) {
			for (CGNode target : callGraph.getPossibleTargets(node, invoke.getCallSite())) {
				IR targetIR = target.getIR();

				if (targetIR != null)
					for (SSAInstruction instruction : targetIR.getInstructions())
						if (instruction instanceof SSAReturnInstruction ret && ret.getResult() >= 0
								&& !isValueKnown(target, ret.getResult(), callGraph, builder, seen))
							return false;
			}

			return true;
		}

		int[] parameters = ir.getSymbolTable().getParameterValueNumbers();

		for (int i = 0; i < parameters.length; i++)
			if (parameters[i] == value) {
				if (i == 0)
					return false; // The function object itself.

				String[] names = ir.getLocalNames(0, value);
				String name = names != null && names.length == 1 ? names[0] : null;
				return isArgumentKnownAtEveryCallSite(Set.of(node), i, name, callGraph, builder, seen);
			}

		return true;
	}

	/**
	 * Computes whether this {@link Function}'s body, or code it calls, may create a Keras layer's variables ({@link LayerBuildAnalysis}),
	 * storing the result for {@link #getMayBuildLayers()}, whether its receiver is a Keras model, for {@link #getReceiverIsModel()}, and,
	 * for a function that may build a layer and whose receiver isn't known to be a model, the shape of layer building that changes its
	 * behavior, for {@link #getLayerBuildShape()}. When the function has no call-graph node, the result is left undetermined, mirroring
	 * {@link #computeReshapesWithScalarShape(CallGraph, PythonSSAPropagationCallGraphBuilder, TensorTypeAnalysis)}.
	 *
	 * @param callGraph The call graph, holding the function's nodes.
	 * @param builder The call-graph builder, which the engine asks for the APIs a call invokes.
	 * @param tensorTypedKeys The pointer keys the tensor-type analysis types as tensors, which decide a branch on a tensor.
	 */
	public void computeMayBuildLayers(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " may build a layer.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " may build a layer without a call graph node.");
			return;
		}

		// A function may have several call-graph nodes; it may build a layer if any of them may.
		LayerBuildAnalysis analysis = new LayerBuildAnalysis(callGraph, builder, tensorTypedKeys);
		this.mayBuildLayers = nodes.stream().anyMatch(analysis::mayBuildLayers);

		// A method whose first parameter isn't named `self` is one by what the engine shows that parameter to hold.
		boolean method = this.isMethod() || analysis.hasReceiver(nodes);

		// Such a method's receiver is asked for only when every call binds it. A `staticmethod` that is passed a model of its own class is
		// called as no method of that model, and it shares one function among the models passed, so it isn't exempt as a model's method.
		boolean bound = this.isMethod() || method && analysis.isCalledBound(nodes);

		// The receiver is a model iff it is at every node, and not one iff it is not one at every node; otherwise it is unknown.
		Set<Boolean> receiverIsModel = nodes.stream().map(node -> analysis.receiverIsModel(node, bound))
				.collect(Collectors.toCollection(HashSet::new));
		this.receiverIsModel = receiverIsModel.size() == 1 ? receiverIsModel.iterator().next() : null;

		// Only a function the precondition may refuse is checked for the shapes that change behavior.
		if (this.mayBuildLayers && !TRUE.equals(this.receiverIsModel))
			analysis.getShape(nodes, method).ifPresent(verdict -> {
				this.layerBuildShape = verdict.shape();
				this.layerBuildDetail = verdict.detail();
			});

		LOG.info(this + (this.mayBuildLayers ? " may build a layer." : " builds no layer.") + " Its receiver is a model: "
				+ this.receiverIsModel + ". Its layer-build shape: " + this.layerBuildShape
				+ (this.layerBuildDetail == null ? "" : " (" + this.layerBuildDetail + ")") + ".");
	}

	/**
	 * The shape of layer building for which this {@link Function} is refused with {@link PreconditionFailure#MAY_BUILD_LAYERS},
	 * {@code null} if none holds or it was not checked. Computed by
	 * {@link #computeMayBuildLayers(CallGraph, PythonSSAPropagationCallGraphBuilder, Map)} for a function that may build a layer and whose
	 * receiver isn't known to be a model.
	 *
	 * @return The shape that holds, or null.
	 */
	public LayerBuildShape getLayerBuildShape() {
		return this.layerBuildShape;
	}

	/**
	 * True iff this {@link Function}'s body, or code it calls, may create a Keras layer's variables, {@code null} if undetermined.
	 *
	 * @return True iff a layer's variable creation may be reachable from this function; null if undetermined.
	 */
	public Boolean getMayBuildLayers() {
		return this.mayBuildLayers;
	}

	/**
	 * True iff this {@link Function}'s receiver is known to be a Keras model, false iff it is known not to be one, {@code null} if unknown
	 * or undetermined. Computed by {@link #computeMayBuildLayers(CallGraph, PythonSSAPropagationCallGraphBuilder, Map)}.
	 *
	 * @return True iff the receiver is a Keras model, false iff it is not one, null if unknown.
	 */
	public Boolean getReceiverIsModel() {
		return this.receiverIsModel;
	}

	/**
	 * Computes whether this {@link Function}'s body, or code it calls, reads a tensor-typed or scalar-valued field that another function
	 * rebinds outside the {@code __init__} or Keras {@code build} that sets the object up, outside the object's construction by the
	 * function that creates it, and outside a module's own top-level bindings ({@link ReboundStateReadAnalysis}), storing the result for
	 * {@link #getHasReboundStateReads()}. When the function has no call-graph node, the result is left undetermined, mirroring the sibling
	 * safety checks. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1076,
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1165 and
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1365.
	 *
	 * @param callGraph The call graph, walked to the function's callees and over the whole program for the writers.
	 * @param pointerAnalysis The pointer analysis, whose heap model names the fields read and written.
	 * @param tensorTypedKeys The pointer keys the tensor-type analysis types as tensors (see {@link Util#computeTensorTypedOrigins}).
	 */
	public void computeReboundStateReads(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " reads rebound state.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " reads rebound state without a call graph node.");
			return;
		}

		Optional<String> write = new ReboundStateReadAnalysis(callGraph, pointerAnalysis, tensorTypedKeys).readsReboundState(nodes)
				.map(ReboundStateReadAnalysis.ReboundWrite::describe);
		this.hasReboundStateReads = write.isPresent();
		this.reboundStateWrite = write.orElse(null);
		LOG.info(this + " reads rebound state: " + this.hasReboundStateReads + write.map(w -> " (" + w + ")").orElse("") + ".");
	}

	/**
	 * True iff this {@link Function} reads a tensor-typed or scalar-valued field that another function rebinds outside the methods setting
	 * its object up, {@code null} if undetermined (issue 1076).
	 *
	 * @return True iff this function reads rebound tensor state, null if undetermined.
	 */
	public Boolean getHasReboundStateReads() {
		return this.hasReboundStateReads;
	}

	/**
	 * Computes the eager-effective dtypes each parameter's direct consumers impose (see {@link EagerCoercionAnalysis}), storing a
	 * per-parameter pin when the set is a singleton that diverges from the parameter's own dtype evidence, and the conflicting verdict for
	 * {@link #getHasConflictingEagerDtypeCoercions()} when some parameter's set is plural. An indeterminate collection (a partner operand
	 * with ⊤ dtype) fires neither, the allowing direction. A pair of parameters combined directly with each other under single, divergent
	 * evidence also sets the conflicting verdict (#878): no single signature, and no bare decorator, reproduces eager coercion there. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/861, Case 1.
	 *
	 * @param callGraph The call graph.
	 * @param tensorTypeAnalysis The tensor-type analysis whose typing supplies partner-operand dtypes.
	 * @param pointerAnalysis The pointer analysis, used to resolve a coercing call's callee.
	 */
	public void computeEagerDtypeCoercions(CallGraph callGraph, TensorTypeAnalysis tensorTypeAnalysis,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine eager-effective dtypes for " + this + ".", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine eager-effective dtypes for " + this + " without a call graph node.");
			return;
		}

		EagerCoercionAnalysis analysis = new EagerCoercionAnalysis(tensorTypeAnalysis, pointerAnalysis);
		List<Parameter> parameters = this.getParameters();
		boolean conflicting = false;
		Map<Parameter, DType> pins = new HashMap<>();
		Set<Parameter> changed = new HashSet<>();

		for (int position = 0; position < parameters.size(); position++) {
			Parameter parameter = parameters.get(position);

			// Keyword-only parameters are excluded: their IR value-number ordering relative to the positional block is unproven,
			// and a misaligned lookup here could pin the wrong dtype. Positional parameters map to value slots by list position
			// (keyword-only entries trail the positional block in `getParameters()`, so skipping them keeps `position` aligned).
			if (parameter.isSelf() || parameter.isKeywordOnly())
				continue;

			// Merge outcomes across the function's nodes (contexts): dtypes union, indeterminate if any node is, parameter partners
			// mapped back to their declared parameters by value slot.
			Set<DType> dtypes = new HashSet<>();
			boolean indeterminate = false;
			Set<Parameter> parameterPartners = new HashSet<>();

			for (CGNode node : nodes) {
				IR ir = node.getIR();

				if (ir == null)
					continue;

				int[] parameterValues = ir.getSymbolTable().getParameterValueNumbers();

				// Value slot 0 is the callable itself; declared parameter `position` sits at `position + 1`.
				if (position + 1 >= parameterValues.length)
					continue;

				// The fed-versus-imposed question, which the pin below cannot ask (wala/ML#838). UNRESOLVED is deliberately not
				// folded in with CHANGED: it means the fed side could not be established, not that it diverges, and declining on it
				// would cost a working function its transformation. Recorded, never treated as safe, never silently dropped.
				PointerKey parameterKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, parameterValues[position + 1]);
				AppliedDTypeCoercion coercion = tensorTypeAnalysis.getAppliedDTypeCoercions().get(parameterKey);

				if (coercion != null && coercion.resolution() == Resolution.CHANGED) {
					changed.add(parameter);
					LOG.info("Parameter " + parameter.getName() + " of " + this + " is fed " + coercion.fed() + " where its consumers "
							+ "impose " + coercion.imposed() + "; the conversion needs reproducing at the trace boundary.");
				}

				EagerCoercionAnalysis.Outcome outcome = analysis.eagerEffectiveDtypes(node, parameterValues[position + 1]);
				dtypes.addAll(outcome.dtypes());
				indeterminate |= outcome.indeterminate();

				for (int partnerValue : outcome.parameterPartners())
					for (int slot = 1; slot < parameterValues.length; slot++)
						if (parameterValues[slot] == partnerValue && slot - 1 < parameters.size()) {
							Parameter partner = parameters.get(slot - 1);

							// A keyword-only partner's slot alignment is unproven (the same exclusion the outer loop applies).
							if (!partner.isSelf() && !partner.isKeywordOnly())
								parameterPartners.add(partner);

							break;
						}
			}

			// A partner that is another parameter imposes nothing (wala/ML#828's exclusion), but a definite evidence divergence
			// between the pair is a definite hazard (#878): the eager program's survival implies a weak operand whose identity the
			// pair alone cannot decide, either-orientation pin breaks one reading, a spec naming the fed dtypes raises at the op,
			// and the bare decorator materializes the weak argument at its own dtype and raises the same way. No transformation
			// survives, which is this precondition's plural-set meaning. ⊤ or plural evidence on either side stays allowing, the
			// established polarity.
			DType own = singleEvidenceDtype(parameter);

			if (own != null)
				for (Parameter partner : parameterPartners) {
					DType partnerDtype = singleEvidenceDtype(partner);

					if (partnerDtype != null && partnerDtype != own) {
						conflicting = true;
						LOG.info("Parameters " + parameter.getName() + " and " + partner.getName() + " of " + this
								+ " are combined with each other under divergent evidence (" + own + " vs. " + partnerDtype + ").");
					}
				}

			if (indeterminate) {
				LOG.info("Parameter " + parameter.getName() + " of " + this + " has an indeterminate eager-effective dtype set.");
				continue;
			}

			if (dtypes.size() > 1) {
				conflicting = true;
				LOG.info("Parameter " + parameter.getName() + " of " + this + " has conflicting eager-effective dtypes: " + dtypes + ".");
			} else if (dtypes.size() == 1) {
				DType eagerEffective = dtypes.iterator().next();
				Set<DType> parameterDtypes = parameter.getTensorTypes().stream().map(TensorType::getDType).collect(Collectors.toSet());

				// The pin exists only on a determinate divergence: the parameter's own evidence is a single concrete dtype that
				// differs from the eager-effective one. Matching dtypes need no repair; ⊤ or mixed parameter evidence already drops
				// the spec elsewhere.
				if (parameterDtypes.size() == 1) {
					DType parameterDtype = parameterDtypes.iterator().next();

					if (parameterDtype != DType.UNKNOWN && parameterDtype != eagerEffective) {
						pins.put(parameter, eagerEffective);
						LOG.info("Parameter " + parameter.getName() + " of " + this + " pins to the eager-effective dtype " + eagerEffective
								+ " (evidence " + parameterDtype + ").");
					}
				}
			}
		}

		this.hasConflictingEagerDtypeCoercions = conflicting;
		this.eagerEffectiveDtypePins = pins;
		this.changedDtypeCoercions = changed;
	}

	/**
	 * Reduces a container parameter's per-position element evidence into a nested specification entry, or records the reason a position
	 * could not be reduced. The sequence reduction of #781, shared by the two routes that reach it: a parameter whose own evidence is
	 * unusable, and one whose own evidence exists but is outranked by the elements it is the union of (#888).
	 *
	 * @param param The container parameter whose elements to reduce. Its element types must be non-null.
	 * @param specByParameter Receives the nested entry when every position reduces.
	 * @param blocking Receives every drop reason of every position that does not reduce otherwise, in position order, the first position's
	 *        first reason first.
	 */
	private void reduceContainerElements(Parameter param, Map<Parameter, InputSignature.SpecEntry> specByParameter,
			Map<Parameter, Set<AbsenceReason>> blocking) {
		List<Set<TensorType>> elements = param.getContainerElementTypes();
		List<TensorType> reduced = new ArrayList<>(elements.size());
		boolean dropped = false;

		// Each position reduces independently of the others, so one that bottoms does not deny the premise of the next, and every
		// position is reduced so that each one's reasons are reported.
		for (int j = 0; j < elements.size(); j++) {
			Optional<TensorType> elementSpec = inferSpec(elements.get(j));

			if (elementSpec.isPresent())
				reduced.add(elementSpec.get());
			else {
				dropped = true;

				for (AbsenceReason reason : this.reportElementDrop(param, j, elements.get(j)))
					addBlockingReason(blocking, param, reason);
			}
		}

		if (!dropped)
			specByParameter.put(param, new InputSignature.Sequence(reduced));
	}

	/**
	 * True iff some parameter is fed a dtype its consumers do not impose and no emitted specification will carry the conversion. The repair
	 * lives in the specification, so it is unavailable exactly when none is written: inference is off, or inference is on and the
	 * specification turns out to be absent.
	 *
	 * @return True iff a required boundary conversion cannot be written.
	 */
	private boolean requiresUnwritableEagerDtypePin() {
		if (this.changedDtypeCoercions.isEmpty())
			return false;

		if (!this.getInferInputSignatures())
			return true;

		return !(this.inferInputSignature() instanceof InferenceResult.Inferred);
	}

	/**
	 * The single concrete dtype of a parameter's own evidence, or {@code null} when the evidence is absent, plural, or ⊤.
	 *
	 * @param parameter The parameter whose evidence to reduce.
	 * @return The single concrete evidence dtype, or {@code null} if none.
	 */
	private static DType singleEvidenceDtype(Parameter parameter) {
		Set<DType> dtypes = parameter.getTensorTypes().stream().map(TensorType::getDType).collect(Collectors.toSet());

		if (dtypes.size() != 1)
			return null;

		DType only = dtypes.iterator().next();
		return only == null || only == DType.UNKNOWN ? null : only;
	}

	/**
	 * True iff some parameter's direct consumers impose more than one concrete eager-effective dtype, {@code null} if undetermined.
	 *
	 * @return True iff no single input signature reproduces eager coercion, null if undetermined.
	 */
	public Boolean getHasConflictingEagerDtypeCoercions() {
		return this.hasConflictingEagerDtypeCoercions;
	}

	/**
	 * Computes whether a NumPy array some call site passes for a parameter has an element, read by a subscript, that the body combines with
	 * a value of another dtype (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1111). Eagerly the element is a NumPy
	 * scalar, which the operation converts to its other operand's dtype; traced, the array is a tensor of its own dtype, whose element the
	 * operation rejects. No input signature repairs this: a signature casting the array to the imposed dtype changes every other read of
	 * it. Whether the argument is an array is the engine's fact, the NumPy producing-library origin of the value the call site passes; the
	 * element's dtype and the dtypes its consumers impose are the tensor-type analysis's, read as
	 * {@link EagerCoercionAnalysis#divergentElementDtypes} reads them.
	 *
	 * @param callGraph The call graph.
	 * @param tensorTypeAnalysis The tensor-type analysis whose typing supplies the element's and its partner operands' dtypes.
	 * @param pointerAnalysis The pointer analysis, used to resolve a call site's arguments and a coercing call's callee.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their producing-library origins (see
	 *        {@link Util#computeTensorTypedOrigins}).
	 */
	public void computeNumpyElementDtypeCoercions(CallGraph callGraph, TensorTypeAnalysis tensorTypeAnalysis,
			PointerAnalysis<InstanceKey> pointerAnalysis, Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block.
			LOG.warn("Can't determine whether " + this + " combines an element of a NumPy argument with another dtype.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block.
			LOG.info("Can't determine whether " + this + " combines an element of a NumPy argument with another dtype without a call "
					+ "graph node.");
			return;
		}

		List<Parameter> parameters = this.getParameters();
		EagerCoercionAnalysis analysis = null;
		boolean divergent = false;

		for (int position = 0; position < parameters.size() && !divergent; position++) {
			Parameter parameter = parameters.get(position);

			// Keyword-only parameters are excluded, as in `computeEagerDtypeCoercions`: their value-slot alignment is unproven.
			if (parameter.isSelf() || parameter.isKeywordOnly()
					|| !argumentKinds(parameter, nodes, callGraph, pointerAnalysis, tensorTypedKeys).contains(ArgumentKind.NUMPY))
				continue;

			// Built only once some parameter is passed an array, since indexing the tensor types is the expensive part.
			if (analysis == null)
				analysis = new EagerCoercionAnalysis(tensorTypeAnalysis, pointerAnalysis);

			for (CGNode node : nodes) {
				IR ir = node.getIR();

				if (ir == null)
					continue;

				int[] parameterValues = ir.getSymbolTable().getParameterValueNumbers();

				// Value slot 0 is the callable itself; declared parameter `position` sits at `position + 1`.
				if (position + 1 >= parameterValues.length)
					continue;

				Set<DType> imposed = analysis.divergentElementDtypes(node, parameterValues[position + 1]);

				if (!imposed.isEmpty()) {
					divergent = true;
					LOG.info("Parameter " + parameter.getName() + " of " + this + " is passed a NumPy array whose elements are combined "
							+ "with values of dtype " + imposed + ".");
					break;
				}
			}
		}

		this.hasNumpyElementDtypeCoercions = divergent;
	}

	/**
	 * True iff a NumPy array some call site passes for a parameter has an element the body combines with a value of another dtype,
	 * {@code null} if undetermined.
	 *
	 * @return True iff tracing changes the dtype at which an element of a NumPy argument is combined, null if undetermined.
	 */
	public Boolean getHasNumpyElementDtypeCoercions() {
		return this.hasNumpyElementDtypeCoercions;
	}

	/**
	 * Computes whether some call site receives a NumPy array from this function
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1199). Eagerly, a function that only slices and combines an
	 * array it is passed returns an array; under {@code tf.function}, the array crosses the boundary as a tensor, and the function returns
	 * a tensor. Whether a call's result is an array is the engine's fact, the NumPy producing-library origin of the value the call site
	 * receives, which follows the argument's origin through the body. A result some path of which is an array counts, even when another
	 * path returns a tensor, since the caller taking the first path receives an array today.
	 *
	 * @param callGraph The call graph.
	 * @param pointerAnalysis The pointer analysis, used to resolve a call site's result.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their producing-library origins (see
	 *        {@link Util#computeTensorTypedOrigins}).
	 */
	public void computeReturnsNumpyArray(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			// Undeterminable; leave null so the precondition does not block. Untested: no fixture makes resolving the function's method
			// reference fail.
			LOG.warn("Can't determine whether " + this + " returns a NumPy array to a caller.", e);
			return;
		}

		if (nodes.isEmpty()) {
			// Undeterminable without a call-graph node; leave null so the precondition does not block. Untested: this runs only for a
			// function with a tensor parameter, which the analysis can type only from a call-graph node.
			LOG.info("Can't determine whether " + this + " returns a NumPy array to a caller without a call graph node.");
			return;
		}

		this.returnsNumpyArray = false;

		for (CGNode node : nodes)
			for (CGNode predecessor : Iterator2Iterable.make(callGraph.getPredNodes(node))) {
				IR ir = predecessor.getIR();

				// A caller with no IR has no local to read. Untested: every caller the fixtures reach, program code or a library summary,
				// has IR.
				if (ir == null)
					continue;

				for (CallSiteReference site : Iterator2Iterable.make(callGraph.getPossibleSites(predecessor, node)))
					for (SSAAbstractInvokeInstruction instruction : ir.getCalls(site)) {
						// Untested: every Python invoke defines its result, so this guards only against another instruction kind.
						if (instruction.getNumberOfReturnValues() == 0)
							continue;

						PointerKey resultKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(predecessor,
								instruction.getReturnValue(0));

						Set<TensorOrigin> origins = tensorTypedKeys.get(resultKey);

						// Origins merge only where paths do, and an operation mixing an array with a tensor yields TensorFlow's, so a
						// NumPy origin among others still means some path returns an array.
						if (origins != null && Util.producerOrigins(origins).contains(TensorOrigin.NUMPY)) {
							LOG.info(this + " returns a NumPy array to " + predecessor.getMethod().getSignature() + ".");
							this.returnsNumpyArray = true;
							return;
						}
					}
			}
	}

	/**
	 * True iff some call site receives a NumPy array from this function, {@code null} if undetermined.
	 *
	 * @return True iff tracing would turn the array a caller receives into a tensor, null if undetermined.
	 */
	public Boolean getReturnsNumpyArray() {
		return this.returnsNumpyArray;
	}

	/**
	 * Computes which of {@code functions} have every known call path dominated by a hybridized caller (issue 767, phase 1), delegating to
	 * the package-private {@link CallerCoverageAnalysis}. Hybridization must already be computed for every function.
	 *
	 * @param functions Every function under analysis in the project.
	 * @param callGraph The call graph.
	 * @return The covered subset.
	 */
	public static Set<Function> computeCallerCoverage(Set<Function> functions, CallGraph callGraph) {
		return CallerCoverageAnalysis.computeCovered(functions, callGraph);
	}

	/**
	 * Sets whether every known call path to this {@link Function} is dominated by a hybridized caller (the processor's project-wide
	 * caller-coverage pass; issue 767).
	 *
	 * @param callerCovered Whether this function is caller-covered.
	 */
	public void setCallerCovered(boolean callerCovered) {
		this.callerCovered = callerCovered;
	}

	/**
	 * True iff every known call path to this {@link Function} is dominated by a hybridized caller, {@code null} if not computed.
	 *
	 * @return True iff this function is caller-covered, null if not computed.
	 */
	public Boolean getCallerCovered() {
		return this.callerCovered;
	}

	/**
	 * TensorFlow ops whose public signature is exactly {@code (x, name=None)}, so a second positional argument binds to {@code name}. Keyed
	 * by the trailing attribute name; {@code tf.sqrt} and {@code tf.math.sqrt} resolve to the same op and both match. Generated by
	 * enumerating the {@code tf}, {@code tf.math}, {@code tf.linalg}, and {@code tf.nn} namespaces of TensorFlow 2.9.3 with
	 * {@code inspect.signature} and keeping the callables with exactly the positional-or-keyword parameters {@code x} and {@code name}.
	 */
	private static final Set<String> UNARY_TENSORFLOW_OP_NAMES = Set.of("abs", "acos", "acosh", "asin", "asinh", "atan", "atanh",
			"bessel_i0", "bessel_i0e", "bessel_i1", "bessel_i1e", "ceil", "conj", "cos", "cosh", "digamma", "erf", "erfc", "erfcinv",
			"erfinv", "exp", "expm1", "floor", "invert_permutation", "is_finite", "is_inf", "is_nan", "is_non_decreasing",
			"is_strictly_increasing", "lbeta", "lgamma", "log", "log1p", "log_sigmoid", "logical_not", "ndtri", "negative", "reciprocal",
			"reciprocal_no_nan", "rint", "round", "rsqrt", "sigmoid", "sign", "sin", "sinh", "sqrt", "square", "tan", "tanh", "trace");

	/**
	 * Module aliases under which the fixture and subject code reference TensorFlow. The syntactic scan only recognizes an attribute chain
	 * rooted at one of these names; other import forms (e.g., {@code from tensorflow import sqrt}) are conservatively skipped.
	 */
	private static final Set<String> TENSORFLOW_MODULE_ALIASES = Set.of("tf", "tensorflow");

	/**
	 * The export paths, after the TensorFlow module alias, of the TensorFlow APIs whose {@code name} parameter defaults to a string and
	 * that raise under tracing when passed {@code None}: the explicit {@code None} overrides the default, and the name scope they open has
	 * neither a name nor a default name. Measured by calling, with {@code name=None} inside {@code tf.function}, every public function of
	 * TensorFlow 2.9.3 whose {@code name} defaults to a string; only {@code boolean_mask} and {@code matrix_transpose} raise, and these are
	 * every path that resolves to either. Keyed by the full path rather than the trailing name, since {@code tf.ragged.boolean_mask} and
	 * {@code tf.transpose} share trailing names and accept {@code None}
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1087).
	 */
	private static final Set<String> STRING_DEFAULT_NAME_OP_PATHS = Set.of("boolean_mask", "compat.v1.boolean_mask",
			"compat.v2.boolean_mask", "linalg.matrix_transpose", "compat.v1.matrix_transpose", "compat.v1.linalg.matrix_transpose",
			"compat.v1.linalg.transpose", "compat.v2.linalg.matrix_transpose");

	/**
	 * Computes whether this {@link Function}'s body passes a non-string constant where a TensorFlow API declares its {@code name}
	 * parameter, or {@code None} where the API's own default name is a string, storing the result for
	 * {@link #getHasInvalidNameArguments()}. Eager execution never validates the name, but tracing opens a name scope with it and raises,
	 * so such a function must not be hybridized. Unlike its sibling safety checks, this is a purely syntactic scan of the body; no call
	 * graph is consulted. Mirrors the siblings' undetermined discipline: if the body cannot be scanned, the result is left {@code null} and
	 * the precondition does not block. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/814.
	 */
	public void computeInvalidNameArguments() {
		boolean[] found = { false };

		try {
			this.getFunctionDefinition().getFunctionDef().traverse(new VisitorBase() {

				@Override
				public void traverse(SimpleNode node) throws Exception {
					node.traverse(this);
				}

				@Override
				protected Object unhandled_node(SimpleNode node) throws Exception {
					return null;
				}

				@Override
				public Object visitCall(Call node) throws Exception {
					if (passesInvalidNameArgument(node))
						found[0] = true;
					// Keep descending; the motivating case nests the offending call inside other calls.
					node.traverse(this);
					return null;
				}
			});
		} catch (Exception e) {
			// Undeterminable; leave null so the precondition does not block, mirroring the sibling safety checks.
			LOG.warn("Can't determine whether " + this + " passes an invalid name argument.", e);
			return;
		}

		this.hasInvalidNameArguments = found[0];

		LOG.info(this + (found[0] ? " passes an invalid name argument." : " passes no invalid name arguments."));
	}

	/**
	 * True iff the given call passes a non-string constant where the callee declares its {@code name} parameter, or passes {@code None} by
	 * keyword to one of {@link #STRING_DEFAULT_NAME_OP_PATHS}. A keyword {@code name=...} argument binds unambiguously for any TensorFlow
	 * callee; a positional argument is only recognized for the ops in {@link #UNARY_TENSORFLOW_OP_NAMES}, whose signatures declare
	 * {@code name} second.
	 *
	 * @param call A call in this {@link Function}'s body.
	 * @return True iff the call passes an invalid {@code name} argument.
	 */
	private boolean passesInvalidNameArgument(Call call) {
		if (!isTensorFlowRooted(call.func))
			return false;

		if (call.keywords != null)
			for (keywordType keyword : call.keywords)
				if (keyword.arg instanceof NameTok && "name".equals(((NameTok) keyword.arg).id)) {
					if (isNonStringConstant(keyword.value))
						return this.passesUnconditionally();

					if (STRING_DEFAULT_NAME_OP_PATHS.contains(tensorFlowPath(call.func)) && keyword.value instanceof Name value) {
						if ("None".equals(value.id))
							return this.passesUnconditionally();

						if (this.isUnreboundNoneParameter(value.id)) {
							this.forwardedNoneNameParameters.add(value.id);
							return true;
						}
					}
				}

		String calleeName = NodeUtils.getRepresentationString(call.func);

		if (calleeName != null && UNARY_TENSORFLOW_OP_NAMES.contains(calleeName) && call.args != null && call.args.length >= 2
				&& isNonStringConstant(call.args[1]))
			return this.passesUnconditionally();

		return false;
	}

	/**
	 * Records that this {@link Function}'s body passes an invalid name argument whatever its callers pass.
	 *
	 * @return True, the call's verdict.
	 */
	private boolean passesUnconditionally() {
		this.unconditionalInvalidNameArguments = true;
		return true;
	}

	/**
	 * True iff the given name is a parameter of this {@link Function} that defaults to {@code None} and that the body never rebinds (as
	 * {@code name = name or "kept"} does), so it is {@code None} whenever a call omits it.
	 *
	 * @param id The name.
	 * @return True iff {@code id} is an unrebound parameter defaulting to {@code None}.
	 */
	private boolean isUnreboundNoneParameter(String id) {
		return this.getParameters().stream().anyMatch(p -> id.equals(p.getName()) && p.defaultsToNone()) && !this.rebinds(id);
	}

	/**
	 * True iff this {@link Function}'s body binds the given name: assigns it, or names it as a loop, {@code with}, or comprehension target.
	 *
	 * @param id The name.
	 * @return True iff the body binds {@code id}, or if the body cannot be scanned.
	 */
	private boolean rebinds(String id) {
		boolean[] found = { false };

		try {
			for (stmtType statement : this.getFunctionDefinition().getFunctionDef().body)
				statement.accept(new VisitorBase() {

					@Override
					public void traverse(SimpleNode node) throws Exception {
						node.traverse(this);
					}

					@Override
					protected Object unhandled_node(SimpleNode node) throws Exception {
						return null;
					}

					@Override
					public Object visitName(Name node) throws Exception {
						if (id.equals(node.id) && (node.ctx == expr_contextType.Store || node.ctx == expr_contextType.AugStore))
							found[0] = true;
						return null;
					}
				});
		} catch (Exception e) {
			LOG.warn("Can't determine whether " + this + " rebinds " + id + ".", e);
			return true;
		}

		return found[0];
	}

	/**
	 * The attribute path of the given callee after its TensorFlow module alias (e.g., {@code compat.v1.boolean_mask} for
	 * {@code tf.compat.v1.boolean_mask}), or {@code null} if it is not an attribute chain rooted at one.
	 *
	 * @param callee A call's callee expression.
	 * @return The path after the alias, or {@code null}.
	 */
	private static String tensorFlowPath(exprType callee) {
		Deque<String> path = new ArrayDeque<>();
		exprType node = callee;

		while (node instanceof Attribute attribute && attribute.attr instanceof NameTok attr) {
			path.addFirst(attr.id);
			node = attribute.value;
		}

		return node instanceof Name root && TENSORFLOW_MODULE_ALIASES.contains(root.id) && !path.isEmpty() ? String.join(".", path) : null;
	}

	/**
	 * True iff the given expression is an attribute chain rooted at a TensorFlow module alias (e.g., {@code tf.sqrt},
	 * {@code tf.math.sqrt}).
	 *
	 * @param expression The expression to inspect.
	 * @return True iff the expression is rooted at a TensorFlow module alias.
	 */
	private static boolean isTensorFlowRooted(exprType expression) {
		exprType root = expression;

		while (root instanceof Attribute)
			root = ((Attribute) root).value;

		return root instanceof Name && TENSORFLOW_MODULE_ALIASES.contains(((Name) root).id);
	}

	/**
	 * True iff the given expression is a constant that is definitely not a string: a numeric literal, a boolean literal, or a TensorFlow
	 * dtype constant (e.g., {@code tf.float32}). {@code None} is not flagged here—it is most APIs' declared default for {@code name}, and
	 * {@link #STRING_DEFAULT_NAME_OP_PATHS} lists the APIs it is not—and anything whose value is unknown (a variable, a call) is
	 * conservatively accepted.
	 *
	 * @param expression The expression bound to a {@code name} argument.
	 * @return True iff the expression is a non-string constant.
	 */
	private static boolean isNonStringConstant(exprType expression) {
		if (expression instanceof Num)
			return true;

		if (expression instanceof Name) {
			String id = ((Name) expression).id;
			return "True".equals(id) || "False".equals(id);
		}

		// A dtype constant like `tf.float32` (the word2vec shape). Requiring the TensorFlow root keeps a bare variable that happens to
		// share a dtype's name (e.g., `half`) from being misread as a constant.
		return expression instanceof Attribute && isTensorFlowRooted(expression)
				&& HybridizationParameters.parseDType(expression).isPresent();
	}

	/**
	 * True iff this {@link Function}'s body passes a non-string constant where a TensorFlow API declares its {@code name} parameter,
	 * {@code null} if undetermined.
	 *
	 * @return True iff this function passes an invalid name argument, null if undetermined.
	 */
	public Boolean getHasInvalidNameArguments() {
		return this.hasInvalidNameArguments;
	}

	/**
	 * True iff this {@link Function} calls, directly or transitively, a function whose name argument raises under tracing.
	 *
	 * @return True iff such a call is reachable.
	 */
	public boolean getCallsInvalidNameArguments() {
		return this.callsInvalidNameArguments;
	}

	/**
	 * Sets whether this {@link Function} calls, directly or transitively, a function whose name argument raises under tracing.
	 *
	 * @param callsInvalidNameArguments Whether such a call is reachable.
	 */
	void setCallsInvalidNameArguments(boolean callsInvalidNameArguments) {
		this.callsInvalidNameArguments = callsInvalidNameArguments;
	}

	/**
	 * The parameters, defaulting to {@code None}, that this function's body forwards as the name of an API whose own default name is a
	 * string. A call to this function that omits one passes that API {@code None}.
	 *
	 * @return The forwarded parameters' names.
	 */
	Set<String> getForwardedNoneNameParameters() {
		return Collections.unmodifiableSet(this.forwardedNoneNameParameters);
	}

	/**
	 * True iff this {@link Function}'s body passes an invalid name argument whatever its callers pass: one that is not a forwarded
	 * parameter defaulting to {@code None}.
	 *
	 * @return True iff the body's own invalid name argument does not depend on the call.
	 */
	boolean passesInvalidNameArgumentsUnconditionally() {
		return TRUE.equals(this.hasInvalidNameArguments) && this.unconditionalInvalidNameArguments;
	}

	/**
	 * Computes, over {@code functions}, which call a function whose name argument raises under tracing, directly or through other such
	 * callers, and records it on each (issue 1087). Every function's own {@link #computeInvalidNameArguments()} must already have run.
	 *
	 * @param functions Every function under analysis in the project.
	 * @param callGraph The call graph.
	 */
	public static void computeInvalidNameArgumentCallers(Set<Function> functions, CallGraph callGraph) {
		Set<Function> callers = InvalidNameCallerAnalysis.computeCallers(functions, callGraph);
		functions.forEach(f -> f.setCallsInvalidNameArguments(callers.contains(f)));
	}

	@Override
	public boolean equals(Object obj) {
		if (this == obj)
			return true;
		if ((obj == null) || (this.getClass() != obj.getClass()))
			return false;
		Function other = (Function) obj;
		return Objects.equals(this.functionDefinition, other.functionDefinition);
	}

	/**
	 * True iff the given {@link StaticFieldKey} is Ariadne's binding of a nested definition, which is scoped to the enclosing call like a
	 * local rather than outliving it like a module-level global (whose field is named by the variable alone, for example, {@code x}).
	 * Ariadne names three such bindings:
	 * <ul>
	 * <li>A {@code def}, class, or comprehension nested in a function, by its path under the enclosing code body (for example,
	 * {@code script A.py/f/g} for a {@code g} defined in {@code f}).</li>
	 * <li>Each default of a nested {@code def}, as the translator binds it, by the definition's type and the default's position (for
	 * example, {@code Lscript A.py/f/g_defaults_0}).</li>
	 * <li>Each default of a nested {@code def}, as the parser evaluates it, by the definition's name and the default's position (for
	 * example, {@code g_default_0}). A user global spelled the same way would be read as a binding.</li>
	 * </ul>
	 *
	 * @param staticFieldKey A {@link StaticFieldKey} in a function's mod set.
	 * @return True iff the field is named as one of those bindings.
	 */
	private static boolean isNestedDefinitionBinding(StaticFieldKey staticFieldKey) {
		String fieldName = staticFieldKey.getField().getName().toString();
		return fieldName.startsWith(GLOBAL_PREFIX + SCRIPT_PREFIX) || fieldName.startsWith(GLOBAL_PREFIX + "L" + SCRIPT_PREFIX)
				|| PARSER_DEFAULT_BINDING.matcher(fieldName).matches();
	}

	private Set<PointerKey> filterSideEffects(Iterable<PointerKey> modSet, CallGraph callGraph,
			PointerAnalysis<InstanceKey> pointerAnalysis) throws CoreException {
		Set<PointerKey> ret = new HashSet<>();

		for (PointerKey pointerKey : modSet)
			if (pointerKey instanceof InstanceFieldPointerKey) {
				InstanceFieldPointerKey fieldPointerKey = (InstanceFieldPointerKey) pointerKey;
				InstanceKey instanceKey = fieldPointerKey.getInstanceKey();

				// Handle a special case where the instance is null.
				if (instanceKey instanceof ConstantKey) {
					ConstantKey<?> constantKey = (ConstantKey<?>) instanceKey;
					if (constantKey.getValue() == null)
						continue; // filter this pointer out.
				}

				if (allCreationsWithinClosure(this.getMethodReference(), instanceKey, callGraph))
					continue; // filter this pointer out.

				ret.add(fieldPointerKey);
			} else if (pointerKey instanceof StaticFieldKey staticFieldKey && !isNestedDefinitionBinding(staticFieldKey))
				// A global outlives the call, so writing it is a side-effect wherever the value written was created.
				ret.add(pointerKey);
			else if (pointerKey instanceof LocalPointerKey || pointerKey instanceof StaticFieldKey) {
				OrdinalSet<InstanceKey> pointsToSet = pointerAnalysis.getPointsToSet(pointerKey);

				boolean skipPointerKey = true;

				for (InstanceKey ik : pointsToSet)
					skipPointerKey &= allCreationsWithinClosure(this.getMethodReference(), ik, callGraph);

				if (skipPointerKey && !pointsToSet.isEmpty())
					continue; // filter this pointer out.

				ret.add(pointerKey);
			} else if (pointerKey instanceof AstGlobalPointerKey) {
				AstGlobalPointerKey globalPointerKey = (AstGlobalPointerKey) pointerKey;

				if (!globalPointerKey.equals(GLOBAL_OUTPUT_STREAM_POINTER_KEY) && !globalPointerKey.equals(GLOBAL_FILE_SYSTEM_POINTER_KEY))
					throw new IllegalArgumentException("Not expecting global pointer key: " + globalPointerKey + ".");
				ret.add(globalPointerKey);
			} else
				throw new IllegalArgumentException("Not expecting pointer key: " + pointerKey + " of type: " + pointerKey.getClass() + ".");

		return ret;
	}

	/**
	 * Returns the given mod set less the writes exclusive to Keras lazy-{@code build} protocol methods reachable from the given
	 * {@link CGNode}. A sublayer's {@code build}, reached through the {@code __call__} trampoline, creates the layer's weights once, on the
	 * first call—a framework-sanctioned initialization that {@code tf.function} supports on the first trace—so its writes (the
	 * {@code add_weight} stores and the {@code built} flag) are not the recurring Python side-effects the side-effect precondition guards
	 * against. Subtraction is at write-level granularity (issue 728): a pointer key is subtracted only when every reachable direct writer
	 * of it is a {@code build} method, so a key that {@code build} initializes and a recurring method re-assigns (NLPGNN's
	 * {@code cached_result}) survives and keeps blocking.
	 *
	 * @param modSet The transitive mod set of the function under analysis.
	 * @param node The {@link CGNode} of the function under analysis.
	 * @param callGraph The system {@link CallGraph}.
	 * @param pointerAnalysis The system {@link PointerAnalysis}, used to compute per-node direct mod sets.
	 * @return The pointer keys in {@code modSet} not exclusively written by reachable {@code build} methods.
	 * @throws CoreException If resolving this function's {@link MethodReference} fails.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/720">Issue 720</a>
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/728">Issue 728</a>
	 */
	private Set<PointerKey> subtractBuildProtocolContributions(OrdinalSet<PointerKey> modSet, CGNode node, CallGraph callGraph,
			PointerAnalysis<InstanceKey> pointerAnalysis) throws CoreException {
		MethodReference thisMethodReference = this.getMethodReference();
		ModRef<InstanceKey> modRef = new PythonModRefWithBuiltinFunctions();
		// The Python mod visitor requires the pipeline's own AstHeapModel; wrap only a heap model that isn't already extended.
		ExtendedHeapModel heapModel = pointerAnalysis.getHeapModel() instanceof ExtendedHeapModel ehm ? ehm
				: new DelegatingExtendedHeapModel(pointerAnalysis.getHeapModel());
		Set<PointerKey> buildDirect = new HashSet<>();
		Set<PointerKey> nonBuildDirect = new HashSet<>();
		Set<CGNode> seen = new HashSet<>();
		Deque<CGNode> worklist = new ArrayDeque<>();

		seen.add(node);
		worklist.add(node);

		while (!worklist.isEmpty()) {
			CGNode current = worklist.remove();
			MethodReference reference = current.getMethod().getReference();

			// The function under analysis may itself be a `build` method; its own writes go to the protecting side.
			boolean isBuild = !reference.equals(thisMethodReference)
					&& reference.getDeclaringClass().getName().toString().endsWith("/build");

			(isBuild ? buildDirect : nonBuildDirect).addAll(getDirectMod(current, modRef, heapModel, pointerAnalysis));

			for (Iterator<CGNode> succNodes = callGraph.getSuccNodes(current); succNodes.hasNext();) {
				CGNode next = succNodes.next();

				if (seen.add(next))
					worklist.add(next);
			}
		}

		Set<PointerKey> ret = new HashSet<>();

		for (PointerKey pointerKey : modSet)
			if (!buildDirect.contains(pointerKey) || nonBuildDirect.contains(pointerKey))
				ret.add(pointerKey);

		LOG.info("Subtracted " + (modSet.size() - ret.size()) + " lazy-`build` protocol modified location(s).");

		return ret;
	}

	/**
	 * Returns the direct (non-transitive) mod set of the given {@link CGNode}: the pointer keys its own instructions write, excluding
	 * callee contributions. Memoized in {@link #directModCache} since the per-function closure walks revisit the same nodes.
	 *
	 * @param node The {@link CGNode} whose direct mod set to compute.
	 * @param modRef The {@link ModRef} used to interpret heap-writing instructions.
	 * @param heapModel The {@link ExtendedHeapModel} for pointer-key construction.
	 * @param pointerAnalysis The system {@link PointerAnalysis}.
	 * @return The pointer keys directly written by {@code node}.
	 */
	static Set<PointerKey> getDirectMod(CGNode node, ModRef<InstanceKey> modRef, ExtendedHeapModel heapModel,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		return directModCache.computeIfAbsent(node, n -> {
			Set<PointerKey> ret = new HashSet<>();
			IR ir = n.getIR();

			if (ir != null)
				for (SSAInstruction instruction : Iterator2Iterable.make(ir.iterateNormalInstructions()))
					ret.addAll(modRef.getMod(n, heapModel, pointerAnalysis, instruction, null));

			return ret;
		});
	}

	/**
	 * Returns true iff we should use type hints regardless of a hybridization parameter.
	 *
	 * @return Whether we should use type hints regardless of what is specified in any hybridization parameters.
	 */
	public boolean getAlwaysFollowTypeHints() {
		return this.alwaysFollowTypeHints;
	}

	/**
	 * Returns true iff this {@link Function}'s tensor context should be considered.
	 *
	 * @return true iff this {@link Function}'s tensor context should be considered.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/229">Issue 229</a>
	 */
	public boolean getUseSpeculativeAnalysis() {
		return useSpeculativeAnalysis;
	}

	/**
	 * Returns true iff the refactoring should emit an inferred {@code input_signature} keyword into the generated decorator.
	 *
	 * @return True iff the refactoring should emit an inferred {@code input_signature} keyword into the generated decorator.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/563">Issue 563</a>
	 */
	public boolean getInferInputSignatures() {
		return this.inferInputSignatures;
	}

	public IDocument getContainingDocument() {
		return this.getFunctionDefinition().containingDocument;
	}

	/**
	 * Returns the {@link File} of where this {@link Function} is found.
	 *
	 * @return The {@link File} of where this {@link Function} is found.
	 */
	public File getContainingFile() {
		return this.getFunctionDefinition().containingFile;
	}

	/**
	 * Returns the {@link IFile} of where this {@link Function} is found.
	 *
	 * @return The {@link IFile} of where this {@link Function} is found.
	 */
	public IFile getContainingActualFile() {
		return this.getFunctionDefinition().containingActualFile;
	}

	/**
	 * Returns the Python module name of this {@link Function}.
	 *
	 * @return This {@link Function}'s Python module.
	 */
	public String getContainingModuleName() {
		return this.getFunctionDefinition().containingModuleName;
	}

	public TypeReference getDeclaringClass() throws CoreException {
		String filename = this.getDeclaringClassFilename().orElseThrow();
		String modifiedIdentifier = this.getIdentifier().replace('.', '/');
		String typeName = "Lscript " + filename + "/" + modifiedIdentifier;

		return TypeReference.findOrCreate(PythonTypes.pythonLoader, typeName);
	}

	protected Optional<String> getDeclaringClassFilename() throws CoreException {
		File containingFile = this.getContainingFile();
		List<File> pythonPath = getPythonPath(this.getProject());

		// If the PYTHONPATH isn't specified.
		if (pythonPath.isEmpty())
			// Revert to just the name.
			return Optional.of(containingFile.getName());

		for (File pathEntry : pythonPath) {
			String pathEntryAbsolutePath = pathEntry.getAbsoluteFile().getPath();
			String containingFileAbsolutePath = containingFile.getAbsolutePath();

			if (containingFileAbsolutePath.startsWith(pathEntryAbsolutePath)) {
				// Found it.
				Path pathEntryPath = Paths.get(pathEntryAbsolutePath);
				Path filePath = Paths.get(containingFileAbsolutePath);
				Path scriptRelativePath = pathEntryPath.relativize(filePath);
				return Optional.of(scriptRelativePath.toString());
			}
		}

		return Optional.empty(); // Not found.
	}

	/**
	 * Returns the fully qualified names of this {@link Function}'s decorators. A decorator whose name can't be resolved is left out and
	 * recorded as an {@link Information#UNRESOLVED_DECORATOR} entry (#1121).
	 *
	 * @param monitor For progress monitoring.
	 * @return The names of the decorators that resolve.
	 */
	public Set<String> getDecoratorNames(IProgressMonitor monitor) {
		return this.getDecoratorNames(monitor, true);
	}

	/**
	 * Returns the fully qualified names of this {@link Function}'s decorators.
	 *
	 * @param monitor For progress monitoring.
	 * @param recordFailures True iff a decorator whose name can't be resolved is to be recorded as an
	 *        {@link Information#UNRESOLVED_DECORATOR} entry. False for lookups inside assertions, so that enabling assertions doesn't
	 *        change the entries.
	 * @return The names of the decorators that resolve.
	 */
	private Set<String> getDecoratorNames(IProgressMonitor monitor, boolean recordFailures) {
		SubMonitor progress = SubMonitor.convert(monitor);
		Set<String> ret = new HashSet<>();

		FunctionDefinition definition = this.getFunctionDefinition();
		FunctionDef def = definition.getFunctionDef();
		decoratorsType[] decs = def.decs;

		if (decs != null) {
			progress.setWorkRemaining(decs.length);

			for (decoratorsType decorator : decs)
				try {
					String decoratorFQN = getFQN(decorator, progress.split(1));
					ret.add(decoratorFQN);
				} catch (BadLocationException | AmbiguousDeclaringModuleException | NoDeclaringModuleException
						| NoTextSelectionException e) {
					// Best effort.
					LOG.warn("Can't get name of decorator: " + decorator, e);

					if (recordFailures)
						this.addUnresolvedDecorator(decorator, e);
				}
		}

		return ret;
	}

	/**
	 * Records that the name of the given decorator of this {@link Function} can't be resolved, as an
	 * {@link Information#UNRESOLVED_DECORATOR} warning naming the decorator and the reason, unless that decorator has already been recorded
	 * (#1121). The entry is a warning rather than an error: it doesn't fail the refactoring by itself, since some such lookups fail
	 * legitimately and repeatably, but the decorator is then missing from the reported names and can't be ruled out as the hybridization
	 * decorator.
	 *
	 * @param decorator The decorator whose name can't be resolved.
	 * @param cause Why the name can't be resolved.
	 */
	private void addUnresolvedDecorator(decoratorsType decorator, Exception cause) {
		if (!this.unresolvedDecorators.add(decorator))
			return; // Already recorded.

		this.addWarning(UNRESOLVED_DECORATOR,
				"Can't resolve the name of decorator `" + getFullRepresentationString(decorator.func) + "` ("
						+ cause.getClass().getSimpleName() + "): "
						+ UNRESOLVED_DECORATOR_CAUSES.getOrDefault(cause.getClass(), "its lookup failed") + ".");
	}

	/**
	 * Converts the given {@link decoratorsType} to its corresponding qualified name as a {@link String}.
	 *
	 * @param decorator The decorator in question.
	 * @param monitor For progress monitoring.
	 * @return The corresponding decorator FQN.
	 * @throws NoTextSelectionException If a text selection over the decorator cannot be obtained.
	 * @throws BadLocationException If the decorator's location in the containing document is invalid.
	 * @throws AmbiguousDeclaringModuleException If the declaring module of the decorator cannot be resolved unambiguously.
	 * @throws NoDeclaringModuleException If the decorator has no resolvable declaring module.
	 */
	private String getFQN(decoratorsType decorator, IProgressMonitor monitor)
			throws NoTextSelectionException, BadLocationException, AmbiguousDeclaringModuleException, NoDeclaringModuleException {
		SubMonitor progress = SubMonitor.convert(monitor, 1);

		PySelection selection = Util.getSelection(decorator, this.getContainingDocument());

		return Util.getFullyQualifiedName(decorator, this.getContainingModuleName(), this.getContainingFile(), selection, this.getNature(),
				progress.split(1));
	}

	/**
	 * Returns the first {@link RefactoringStatusEntry} matching the given {@link PreconditionFailure}'s code in this {@link Function}'s
	 * {@link RefactoringStatus}.
	 *
	 * @param failure The {@link PreconditionFailure} whose {@link RefactoringStatusEntry} to find.
	 * @return The first {@link RefactoringStatusEntry} matching the given {@link PreconditionFailure}'s code in this {@link Function}'s
	 *         {@link RefactoringStatus}.
	 */
	public RefactoringStatusEntry getEntryMatchingFailure(PreconditionFailure failure) {
		return this.getStatus().getEntryMatchingCode(Function.PLUGIN_ID, failure.getCode());
	}

	public Set<RefactoringStatusEntry> getErrors() {
		return this.getRefactoringStatusEntries(RefactoringStatusEntry::isError);
	}

	/**
	 * Returns the AST root of the module containing this {@link Function}.
	 *
	 * @return The module's AST root, or {@code null} when it was not available.
	 */
	public SimpleNode getContainingModule() {
		return this.getFunctionDefinition().getContainingModule();
	}

	/**
	 * This {@link Function}'s {@link FunctionDefinition}.
	 *
	 * @return The {@link FunctionDefinition} representing this {@link Function}.
	 */
	protected FunctionDefinition getFunctionDefinition() {
		return this.functionDefinition;
	}

	/**
	 * The one-based line number on which this {@link Function}'s definition begins in its containing file. Distinguishes two bindings of
	 * one name in one module (Python legally rebinds a def), which the name-based identity columns alone cannot; see
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/860.
	 *
	 * @return The definition's beginning line number.
	 */
	public int getBeginningLineNumber() {
		return this.getFunctionDefinition().getFunctionDef().beginLine;
	}

	/**
	 * This {@link Function}'s one-based index among the definitions in its containing file that share its {@link #getIdentifier()}
	 * qualified name, in source order. A name defined once has ordinal 1, so the ordinal never weakens a key it joins.
	 * <p>
	 * It exists because {@link #getBeginningLineNumber()} is a function of the file content <em>above</em> what it identifies, and the
	 * transformation inserts decorator lines above definitions. So the line moves under exactly the operation this tool performs, while an
	 * ordinal does not: decorator insertion adds lines, not definitions. A consumer joining emitted rows against anything captured on a
	 * transformed tree needs a key that survives that.
	 * <p>
	 * The counting rule is shared with the runtime side that also computes it, and is written once in the evaluation repository's
	 * {@code union-emission.py} rather than restated here. The clauses this implementation satisfies, and how: definitions are collected
	 * with {@link FunctionExtractor}, which visits only {@code FunctionDef} nodes and traverses every body, so nested and
	 * conditionally-defined functions are counted whether or not their branch executes, functions inside {@code with}, {@code if} and
	 * {@code try} bodies are reached, and a name rebound by assignment is not counted because an assignment is not a {@code FunctionDef}.
	 * Counting is per qualified name rather than per file, so a module-level {@code f} and a method {@code C.f} are separate sequences that
	 * each start at 1.
	 * <p>
	 * Counted from the module's AST rather than from the rows this evaluator emits. Deriving it from emitted rows would be sound only while
	 * every definition of an emitted name also produces a row, and would fail by renumbering rather than by going missing.
	 * <p>
	 * THE ASSUMPTION THIS RESTS ON, stated because nothing fails loudly when it breaks: the ordinal is a join key only while the
	 * transformation neither adds, removes, nor reorders definitions. It inserts decorators today. If the tool ever synthesizes or moves a
	 * function, rows join and are <em>wrong</em> rather than going missing, which is the misattribution the beginning line was added to
	 * prevent, reintroduced from the other end.
	 *
	 * @return The one-based definition ordinal, which is at least 1.
	 * @see #getBeginningLineNumber()
	 * @see #getIdentifier()
	 */
	public int getDefinitionOrdinal() {
		// READ ONCE into a local. Two reads of a non-volatile field is the racy-single-check shape, and it is unsafe for a reason that
		// outlives the current caller: the second read is UNBOXED, so a reader that saw non-null and then null throws a
		// NullPointerException rather than recomputing. That cannot happen while the field only ever goes null-to-value, which is true
		// today and is exactly the invariant the field's own comment asks a future maintainer not to break. One local removes the
		// dependence on it, and on this accessor having a single caller reached only from sequential loops, which is a fact about today
		// rather than anything enforced.
		Integer memo = this.definitionOrdinal;

		if (memo != null)
			return memo;

		FunctionDefinition definition = this.getFunctionDefinition();
		FunctionDef thisDefinition = definition.getFunctionDef();
		String identifier = this.getIdentifier();

		FunctionExtractor functionExtractor = new FunctionExtractor();

		try {
			definition.getContainingModule().accept(functionExtractor);
		} catch (Exception e) {
			throw new IllegalStateException("Can't walk the module of: " + identifier + ".", e);
		}

		List<FunctionDef> sameName = functionExtractor.getDefinitions().stream().filter(d -> identifier.equals(Util.getQualifiedName(d)))
				.sorted(Comparator.comparingInt(d -> d.beginLine)).toList();

		for (int i = 0; i < sameName.size(); i++)
			if (sameName.get(i) == thisDefinition) {
				// Assigned only on success, so a failed walk is retried rather than cached as an answer.
				this.definitionOrdinal = i + 1;
				return this.definitionOrdinal;
			}

		// The walk starts at this function's own module, so its own definition is always among those found. Failing loudly beats
		// returning a plausible 1, which would silently key two definitions the same.
		throw new IllegalStateException("Definition of " + identifier + " not found in its own module.");
	}

	public Boolean getHasPythonSideEffects() {
		return this.hasPythonSideEffects;
	}

	/**
	 * This {@link Function}'s {@link HybridizationParameters}.
	 *
	 * @return This {@link Function}'s {@link HybridizationParameters}.
	 */
	public HybridizationParameters getHybridizationParameters() {
		return this.hybridizationParameters;
	}

	/**
	 * Returns the qualified name (QN) of this {@link Function}.
	 *
	 * @see <a href="https://peps.python.org/pep-3155">PEP 3155</a>
	 * @return This {@link Function}'s QN.
	 */
	public String getIdentifier() {
		FunctionDefinition functionDefinition = this.getFunctionDefinition();
		FunctionDef functionDef = functionDefinition.getFunctionDef();
		return Util.getQualifiedName(functionDef);
	}

	/**
	 * True iff booleans shouldn't be considered primitives.
	 *
	 * @return True iff boolean values shouldn't be considered primitives.
	 */
	protected boolean getIgnoreBooleans() {
		return this.ignoreBooleans;
	}

	/**
	 * True iff this {@link Function} is hybrid. Note that this only checks the decorator, i.e., whether all invocations of this
	 * {@link Function} are hybridized.
	 *
	 * @return True iff this {@link Function} is hybrid, i.e., whether it is decorated with tf.function.
	 */
	public Boolean isHybrid() {
		return this.hybrid;
	}

	/**
	 * True iff this {@link Function}'s hybridization decorator may be {@code tf.function} or something else, by which of its name's
	 * bindings runs (issue 1364). Such a function is hybrid ({@link #isHybrid()}), and fails
	 * {@link PreconditionFailure#IS_CONDITIONALLY_HYBRID}.
	 *
	 * @return True iff the decorator making this function hybrid may also be something else.
	 */
	public boolean isConditionallyHybrid() {
		return this.conditionallyHybrid;
	}

	/**
	 * True iff this {@link Function} has a decorator that may be {@code tf.function} through an assignment that can't be followed to what
	 * it binds (issue 1364). Such a function, when no other decorator makes it hybrid, fails
	 * {@link PreconditionFailure#HAS_UNDETERMINABLE_DECORATOR}.
	 *
	 * @return True iff a decorator's name is bound by an assignment that can't be followed, and by no binding found to be
	 *         {@code tf.function}.
	 */
	public boolean hasUndeterminableDecorator() {
		return this.undeterminableDecorator != null;
	}

	public Boolean isRecursive() {
		return this.recursive;
	}

	/**
	 * Returns true iff this {@link Function} has at least one parameter that is likely a primitive, other than a boolean when booleans are
	 * ignored, whose value may vary between calls.
	 *
	 * @return True iff this {@link Function} has at least one parameter that is likely a primitive, other than a boolean when booleans are
	 *         ignored, whose value may vary between calls: neither a defaulted parameter that no call supplies nor one bound to the same
	 *         constant at every call. A parameter whose points-to set is empty doesn't count.
	 */
	public Boolean getHasPrimitiveParameter() {
		return this.hasPrimitiveParameter;
	}

	/**
	 * Returns true iff a primitive parameter of this {@link Function} is established to vary between calls: across its calling contexts,
	 * its points-to sets hold at least two distinct primitive constants in the same position.
	 *
	 * @return True iff a parameter counted by {@link #getHasPrimitiveParameter()} is bound to two or more distinct primitive constants in
	 *         one position, false if none is, and null if primitive parameters weren't inferred.
	 */
	public Boolean getHasEstablishedVaryingPrimitiveParameter() {
		return this.hasEstablishedVaryingPrimitiveParameter;
	}

	/**
	 * True iff this {@link Function} likely has a tf.Tensor parameter. Since Python is dynamic, we may not be 100% sure.
	 *
	 * @return True iff this {@link Function} likely has a tf.Tensor parameter.
	 */
	public Boolean getHasTensorParameter() {
		return this.hasTensorParameter;
	}

	public MethodReference getMethodReference() throws CoreException {
		TypeReference typeReference = this.getDeclaringClass();
		return MethodReference.findOrCreate(typeReference, AstMethodReference.fnSelector);
	}

	/**
	 * Returns the {@link IPythonNature} for this {@link Function}.
	 *
	 * @return This {@link Function}'s {@link IPythonNature}.
	 */
	public IPythonNature getNature() {
		return this.getFunctionDefinition().getNature();
	}

	/**
	 * Get the {@link CallGraph} nodes corresponding to this {@link Function}.
	 *
	 * @param callGraph The {@link CallGraph} to search.
	 * @return The nodes in the {@link CallGraph} corresponding to this {@link Function}.
	 * @throws CoreException If resolving this function's {@link MethodReference} fails.
	 * @apiNote There can be multiple nodes for a single {@link Function} under the current representation.
	 */
	Set<CGNode> getNodes(CallGraph callGraph) throws CoreException {
		return getNodes(this.getMethodReference(), callGraph);
	}

	public int getNumberOfParameters() {
		return this.getFunctionDefinition().getFunctionDef().args.args.length;
	}

	/**
	 * Returns this {@link Function}'s positional parameters as {@link Parameter}s. The list is built once in the constructor and is
	 * immutable; empty if the function has no positional parameters.
	 *
	 * @return Unmodifiable list of {@link Parameter}s. Never {@code null}.
	 */
	public List<Parameter> getParameters() {
		return this.parameters;
	}

	public PreconditionSuccess getPassingPrecondition() {
		return this.passingPrecondition;
	}

	public IProject getProject() {
		return this.getFunctionDefinition().getProject();
	}

	public Refactoring getRefactoring() {
		return this.refactoring;
	}

	private Set<RefactoringStatusEntry> getRefactoringStatusEntries(Predicate<? super RefactoringStatusEntry> predicate) {
		return Arrays.stream(this.getStatus().getEntries()).filter(predicate).collect(Collectors.toSet());
	}

	public String getSimpleName() {
		return NodeUtils.getFullRepresentationString(this.getFunctionDefinition().getFunctionDef());
	}

	public RefactoringStatus getStatus() {
		return this.status;
	}

	public Set<Transformation> getTransformations() {
		return Collections.unmodifiableSet(this.transformations);
	}

	public Set<RefactoringStatusEntry> getWarnings() {
		return this.getRefactoringStatusEntries(RefactoringStatusEntry::isWarning);
	}

	@Override
	public int hashCode() {
		return Objects.hash(this.functionDefinition);
	}

	/**
	 * Returns true iff there is at most one {@link RefactoringStatusEntry} for a particular kind of failure.
	 *
	 * @apiNote This is to prevent counting a single kind of failure multiple times. Though that may be valid, I don't believe we have a
	 *          situation like this currently.
	 * @return True iff there is at most one failure per failure kind.
	 */
	public boolean hasOnlyOneFailurePerKind() {
		Map<Integer, List<RefactoringStatusEntry>> failureCodeToEntries = Arrays.stream(this.getStatus().getEntries())
				.filter(RefactoringStatusEntry::isError).collect(Collectors.groupingBy(RefactoringStatusEntry::getCode));

		for (Integer code : failureCodeToEntries.keySet()) {
			List<RefactoringStatusEntry> failuresForCode = failureCodeToEntries.get(code);
			if (failuresForCode.size() > 1)
				return false;
		}

		return true;
	}

	public void inferPrimitiveParameters(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis, IProgressMonitor monitor)
			throws CantInferPrimitiveParametersException, CoreException {
		SubMonitor subMonitor = SubMonitor.convert(monitor, "Infering primitive parameters...", IProgressMonitor.UNKNOWN);
		Set<CGNode> nodes = this.getNodes(callGraph);

		if (nodes.isEmpty())
			throw new CantInferPrimitiveParametersException("Can't infer primitive parameters of " + this + " without a call graph node.");

		// A decorated instance method keeps one trace cache per instance, so a primitive's values are compared per instance (#1394).
		Collection<Set<CGNode>> traceCaches = this.groupNodesByTraceCache(nodes, callGraph, pointerAnalysis);

		subMonitor.beginTask("Examining nodes...", nodes.size());

		for (CGNode nodeRepresentingThisFunction : nodes) {
			IR ir = nodeRepresentingThisFunction.getIR();

			subMonitor.beginTask("Examining explicit parameters (not self)...", ir.getNumberOfParameters() - 1);

			// Start at 1 or 2, depending on whether this is a method or not, because the first value is the function being invoked.
			// FIXME: Also consider kwargs and default args.
			// TODO: I wonder if ir.getParameterValueNumbers() returns kwargs as well.
			for (int paramInx = this.isMethod() ? 2 : 1; paramInx < ir.getNumberOfParameters(); paramInx++) {
				boolean allInstancesArePrimitive = true;
				boolean seenInstance = false;

				int value = ir.getParameter(paramInx);
				PointerKey pointerKeyForLocal = pointerAnalysis.getHeapModel().getPointerKeyForLocal(nodeRepresentingThisFunction, value);
				OrdinalSet<InstanceKey> pointsToSet = pointerAnalysis.getPointsToSet(pointerKeyForLocal);

				subMonitor.beginTask("Examining instances...", pointsToSet.size());

				for (InstanceKey instanceKey : pointsToSet) {
					LOG.info("Parameter of: " + this + " with index: " + paramInx + " points to: " + instanceKey + ".");

					// A value the analysis does not see, such as one a parsed configuration may hold in place of a default
					// (wala/ML#1339), may be like any value it does see, so it rules no primitive out. Beside a primitive, it also keeps
					// the parameter from being invariant, since the set then holds more than one key.
					if (PythonSSAPropagationCallGraphBuilder.isUnknownValue(instanceKey)) {
						subMonitor.worked(1);
						continue;
					}

					seenInstance = true;
					allInstancesArePrimitive &= containsPrimitive(instanceKey, this.getIgnoreBooleans(), pointerAnalysis,
							subMonitor.split(1));
					subMonitor.worked(1);
				}

				if (seenInstance && allInstancesArePrimitive && !this.isDefaultedUnsuppliedPrimitive(paramInx)
						&& !(isInvariantPrimitive(paramInx, traceCaches, pointerAnalysis)
								&& this.isArgumentAlignedAtEveryCallSite(paramInx, nodes, callGraph))) {
					LOG.info(this + " likely has a primitive parameter.");
					this.hasPrimitiveParameter = TRUE;

					if (this.bindsDistinctPrimitiveConstants(paramInx, traceCaches, pointerAnalysis)) {
						LOG.info(this + " has a primitive parameter established to vary.");
						this.hasEstablishedVaryingPrimitiveParameter = TRUE;
						subMonitor.done();
						return;
					}
				}

				subMonitor.worked(1);
			}

			subMonitor.worked(1);
		}

		this.hasEstablishedVaryingPrimitiveParameter = FALSE;

		if (!TRUE.equals(this.hasPrimitiveParameter)) {
			LOG.info(this + " likely does not have a primitive parameter.");
			this.hasPrimitiveParameter = FALSE;
		}

		subMonitor.done();
	}

	/**
	 * The last segments of the engine type names of the TensorFlow bases whose subclasses' instances may share one trace cache. A
	 * {@code tf.function} method of a {@code CompositeTensor} subclass is bound with {@code MethodType}, so every instance shares one trace
	 * cache, which keys the instance by its type spec rather than its identity. {@code TensorShape}, {@code TypeSpec} and {@code DType}
	 * define {@code __eq__} and {@code __hash__}, so equal instances of their subclasses share one cache. The engine resolves no
	 * {@code CompositeTensor} base yet (https://github.com/wala/ML/issues/1524), so a class extending one has an unresolved base, which
	 * also keeps the union.
	 */
	private static final Set<String> SHARED_TENSORFLOW_BASE_NAMES = Set.of("CompositeTensor", "AutoCompositeTensor", "ExtensionType",
			"BatchableExtensionType", "Dataset", "DatasetV2", "Iterator", "OwnedIterator", "RaggedTensor", "SparseTensor", "LinearOperator",
			"TensorShape", "TypeSpec", "TensorSpec", "BoundedTensorSpec", "DType");

	/**
	 * The engine type names, other than the program's classes and TensorFlow's, of the bases that compare their instances by identity.
	 */
	private static final Set<String> IDENTITY_BASE_TYPE_NAMES = Set.of("Lobject", "LRoot");

	/**
	 * The bases, as a class statement writes them, that the engine doesn't resolve but that compare their instances by identity.
	 */
	private static final Set<String> IDENTITY_UNRESOLVED_BASE_NAMES = Set.of("object", "abc.ABC", "ABC");

	/**
	 * The methods whose definition in a class may make its instances compare by value.
	 */
	private static final Set<String> EQUALITY_METHOD_NAMES = Set.of("__eq__", "__hash__");

	/**
	 * The text that ends a module's part of an engine type name of the program.
	 */
	private static final String MODULE_SUFFIX = ".py/";

	/**
	 * The start of the engine type names of TensorFlow's summary classes.
	 */
	private static final String TENSORFLOW_TYPE_PREFIX = "Ltensorflow/";

	/**
	 * Groups the given nodes of this {@link Function} by the trace cache their calls reach once it is decorated. TensorFlow keeps one cache
	 * per instance for a decorated instance method, through {@code Function.__get__}, so a value one instance receives doesn't retrace
	 * another instance's calls. The instance is the points-to set of {@code self}, the IR's parameter after the function object, which
	 * holds every instance a body node is invoked on (#1394). A node whose {@code self} may be several instances contributes to each of
	 * them, and an instance key standing for many runtime instances, such as one allocated in a loop, gathers all their values, so the
	 * grouping is conservative.
	 * <p>
	 * Everything else shares one cache, and so forms one group: a function outside a class body, a {@code staticmethod} or a
	 * {@code classmethod}, a method whose instances may share a cache, as {@link #mayShareTraceCacheAcrossInstances} decides, and a method
	 * one of whose nodes has a {@code self} the analysis does not see.
	 *
	 * @param nodes The {@link CGNode}s representing this {@link Function}, one per calling context.
	 * @param callGraph The call graph, whose class hierarchy holds the engine's classes.
	 * @param pointerAnalysis The {@link PointerAnalysis} for the given nodes.
	 * @return The given nodes, grouped by trace cache.
	 * @throws CoreException If this function's declaring class can't be determined.
	 */
	private Collection<Set<CGNode>> groupNodesByTraceCache(Set<CGNode> nodes, CallGraph callGraph,
			PointerAnalysis<InstanceKey> pointerAnalysis) throws CoreException {
		List<Set<CGNode>> shared = List.of(nodes);

		if (!this.isMethod() || !(this.getFunctionDefinition().getFunctionDef().parent instanceof ClassDef) || this.isStaticOrClassMethod()
				|| this.mayShareTraceCacheAcrossInstances(callGraph))
			return shared;

		Map<InstanceKey, Set<CGNode>> nodesByInstance = new LinkedHashMap<>();

		for (CGNode node : nodes) {
			IR ir = node.getIR();

			if (ir.getNumberOfParameters() < 2)
				return shared;

			PointerKey self = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, ir.getParameter(1));
			OrdinalSet<InstanceKey> instances = pointerAnalysis.getPointsToSet(self);

			if (instances.isEmpty())
				return shared;

			for (InstanceKey instance : instances) {
				if (PythonSSAPropagationCallGraphBuilder.isUnknownValue(instance))
					return shared;

				nodesByInstance.computeIfAbsent(instance, k -> new LinkedHashSet<>()).add(node);
			}
		}

		return nodesByInstance.values();
	}

	/**
	 * Returns true iff this function is decorated with {@code staticmethod} or {@code classmethod}, compared by the decorator's spelling.
	 *
	 * @return True iff a decorator of this function is spelled {@code staticmethod} or {@code classmethod}.
	 */
	// TODO: Recognize an alias of `staticmethod`, such as `builtins.staticmethod`, whose first argument isn't an instance.
	private boolean isStaticOrClassMethod() {
		decoratorsType[] decorators = this.getFunctionDefinition().getFunctionDef().decs;

		if (decorators != null)
			for (decoratorsType decorator : decorators) {
				String name = NodeUtils.getRepresentationString(decorator.func);

				if ("staticmethod".equals(name) || "classmethod".equals(name))
					return true;
			}

		return false;
	}

	/**
	 * Returns true iff the instances of this method's class may share one trace cache, so that their primitive values must be compared
	 * together. {@code Function.__get__} keeps its per-instance caches in a {@code WeakKeyDictionary}, which finds an instance by its hash
	 * and equality, so instances that compare equal share a cache, and a {@code CompositeTensor} instance is bound with {@code MethodType}
	 * to the one cache of the function. Every class {@link #getClassAndBaseNames(IClassHierarchy, TypeName)} walks from the enclosing class
	 * must then be shown to compare its instances by identity:
	 * <ul>
	 * <li>A class of this function's module is found in the module's source, carries no decorator, such as {@code dataclass}, and neither
	 * defines nor assigns {@code __eq__} or {@code __hash__} in its body.</li>
	 * <li>Any other class is {@code object} or a TensorFlow summary class other than one of {@link #SHARED_TENSORFLOW_BASE_NAMES}.</li>
	 * <li>No class has a base the engine doesn't resolve ({@link IPythonClass#getUnresolvedBaseNames()}), such as a {@code namedtuple},
	 * other than {@code object} and {@code abc.ABC}.</li>
	 * </ul>
	 * A class of another module of the program isn't examined, so it is taken to share.
	 *
	 * @param callGraph The call graph, whose class hierarchy holds the engine's classes.
	 * @return True unless every class of the walk is shown to compare its instances by identity.
	 * @throws CoreException If this function's declaring class can't be determined.
	 */
	// TODO: Ask the engine whether a class is a `CompositeTensor` once it records those bases (https://github.com/wala/ML/issues/1524).
	private boolean mayShareTraceCacheAcrossInstances(CallGraph callGraph) throws CoreException {
		String functionTypeName = this.getDeclaringClass().getName().toString();
		String classTypeName = functionTypeName.substring(0, functionTypeName.lastIndexOf('/'));
		int moduleEnd = classTypeName.indexOf(MODULE_SUFFIX);

		if (moduleEnd < 0)
			return true;

		String modulePrefix = classTypeName.substring(0, moduleEnd + MODULE_SUFFIX.length());
		if (!(this.getFunctionDefinition().getContainingModule() instanceof Module module))
			return true;

		IClassHierarchy classHierarchy = callGraph.getClassHierarchy();

		for (TypeName name : getClassAndBaseNames(classHierarchy, TypeName.string2TypeName(classTypeName))) {
			String string = name.toString();

			if (string.startsWith(TENSORFLOW_TYPE_PREFIX)
					&& SHARED_TENSORFLOW_BASE_NAMES.contains(string.substring(string.lastIndexOf('/') + 1)))
				return true;

			IClass cls = classHierarchy.lookupClass(TypeReference.findOrCreate(PythonTypes.pythonLoader, name));

			if (cls instanceof IPythonClass pythonClass
					&& !IDENTITY_UNRESOLVED_BASE_NAMES.containsAll(pythonClass.getUnresolvedBaseNames()))
				return true;

			if (string.startsWith(modulePrefix)) {
				List<ClassDef> classDefs = new ArrayList<>();
				findClassDefs(module.body, string.substring(modulePrefix.length()).split("/"), 0, classDefs);

				if (classDefs.isEmpty() || classDefs.stream().anyMatch(Function::mayCompareByValue))
					return true;
			} else if (!IDENTITY_BASE_TYPE_NAMES.contains(string) && !string.startsWith(TENSORFLOW_TYPE_PREFIX))
				return true;
		}

		return false;
	}

	/**
	 * Adds to the given list every class statement the given path of class names names, starting at the given index in the given body.
	 *
	 * @param body The statements to look in.
	 * @param path The names of the classes, outermost first.
	 * @param index The index in the path of the class to look for in the given body.
	 * @param classDefs The class statements found.
	 */
	private static void findClassDefs(stmtType[] body, String[] path, int index, List<ClassDef> classDefs) {
		if (body == null)
			return;

		for (stmtType statement : body)
			if (statement instanceof ClassDef classDef && classDef.name instanceof NameTok nameTok && path[index].equals(nameTok.id))
				if (index == path.length - 1)
					classDefs.add(classDef);
				else
					findClassDefs(classDef.body, path, index + 1, classDefs);
	}

	/**
	 * Returns true iff the given class statement may make its instances compare by value: it carries a decorator, such as
	 * {@code dataclass}, or its body defines or assigns {@code __eq__} or {@code __hash__}.
	 *
	 * @param classDef The class statement.
	 * @return True iff the class may compare its instances other than by identity.
	 */
	private static boolean mayCompareByValue(ClassDef classDef) {
		if (classDef.decs != null && classDef.decs.length > 0)
			return true;

		if (classDef.body != null)
			for (stmtType statement : classDef.body) {
				if (statement instanceof FunctionDef def && def.name instanceof NameTok nameTok
						&& EQUALITY_METHOD_NAMES.contains(nameTok.id))
					return true;

				if (statement instanceof Assign assign && assign.targets != null)
					for (exprType target : assign.targets)
						if (target instanceof Name targetName && EQUALITY_METHOD_NAMES.contains(targetName.id))
							return true;
			}

		return false;
	}

	/**
	 * Returns true iff the parameter at the given IR parameter index may take at least two distinct primitive constants in the same
	 * position, its points-to sets in the given calling contexts together holding both, so that its value is established to vary. A
	 * position is the parameter itself or an element of a list or a tuple it receives, which {@code tf.function} keys by its contents, so
	 * {@code (t, 1)} and {@code (t, 2)} vary while one {@code (1, 2)} doesn't. A Python scalar of unknown value, the engine's one key per
	 * scalar type (wala/ML#1148), is not a known value and establishes nothing.
	 * <p>
	 * The constants are compared within one trace cache at a time, since a value one cache sees doesn't retrace another, as
	 * {@link #groupNodesByTraceCache} groups the nodes.
	 *
	 * @param irParamIndex The IR parameter index examined by {@link #inferPrimitiveParameters}.
	 * @param traceCaches The {@link CGNode}s representing this {@link Function}, one per calling context, grouped by the trace cache their
	 *        calls reach.
	 * @param pointerAnalysis The {@link PointerAnalysis} for the given nodes.
	 * @return True iff, for some trace cache, some position of the parameter holds two or more distinct primitive constants.
	 */
	private boolean bindsDistinctPrimitiveConstants(int irParamIndex, Collection<Set<CGNode>> traceCaches,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		for (Set<CGNode> nodes : traceCaches) {
			Map<String, Set<InstanceKey>> constantsByPosition = new HashMap<>();
			Set<List<Object>> seen = new HashSet<>();

			for (CGNode node : nodes) {
				IR ir = node.getIR();

				if (irParamIndex >= ir.getNumberOfParameters())
					continue;

				PointerKey pointerKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, ir.getParameter(irParamIndex));

				for (InstanceKey instanceKey : pointerAnalysis.getPointsToSet(pointerKey))
					this.collectPrimitiveConstants(instanceKey, "", pointerAnalysis, constantsByPosition, seen, new HashSet<>());
			}

			if (constantsByPosition.values().stream().anyMatch(constants -> constants.size() > 1))
				return true;
		}

		return false;
	}

	/**
	 * Adds the primitive constants the given {@link InstanceKey} takes on to the given map, under the position each occupies: the given
	 * position for a constant, and a position extended by the index for an element of a list or a tuple. Only a numbered field is a
	 * position. A field the engine records elements under when their position is unknown, such as the contents of {@code append}, holds the
	 * elements of one value, not values of one position, so it establishes nothing; neither do a dict's elements. Other objects are keyed
	 * by their identity, as {@link #containsPrimitive} treats them, so their fields aren't examined.
	 *
	 * @param instanceKey The {@link InstanceKey} in question.
	 * @param position The position of the given {@link InstanceKey} within the parameter's value.
	 * @param pointerAnalysis The {@link PointerAnalysis} corresponding to the given {@link InstanceKey}.
	 * @param constantsByPosition The primitive constants found so far, by position.
	 * @param seen The containers already examined, each with the position it was examined at.
	 * @param path The containers enclosing the given {@link InstanceKey}, so that a container holding itself, directly or through other
	 *        containers, is examined once along any path.
	 */
	private void collectPrimitiveConstants(InstanceKey instanceKey, String position, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<String, Set<InstanceKey>> constantsByPosition, Set<List<Object>> seen, Set<InstanceKey> path) {
		if (isPrimitiveConstant(instanceKey, this.getIgnoreBooleans())) {
			constantsByPosition.computeIfAbsent(position, k -> new HashSet<>()).add(instanceKey);
			return;
		}

		if (!(instanceKey instanceof AllocationSiteInNode || instanceKey instanceof ScopeMappingInstanceKey
				|| instanceKey instanceof ConcreteTypeKey) || !seen.add(List.of(instanceKey, position)))
			return;

		InstanceKey container = instanceKey instanceof ConcreteTypeKey ? instanceKey : getAllocationSiteInNode(instanceKey);
		IClass type = container.concreteType();

		if (!isKeyedByContents(type) || !path.add(container))
			return;

		for (IField field : type.getAllInstanceFields()) {
			String index = field.getName().toString();

			if (!index.chars().allMatch(Character::isDigit) || index.isEmpty())
				continue;

			PointerKey fieldKey = pointerAnalysis.getHeapModel().getPointerKeyForInstanceField(container, field);

			for (InstanceKey element : pointerAnalysis.getPointsToSet(fieldKey))
				this.collectPrimitiveConstants(element, position + "/" + index, pointerAnalysis, constantsByPosition, seen, path);
		}

		path.remove(container);
	}

	/**
	 * Returns true iff the parameter at the given IR parameter index is bound to one constant at every call, and so is exempt from
	 * {@link PreconditionFailure#HAS_PRIMITIVE_PARAMETERS} and from {@link PreconditionSuccess#P3}: in every calling context, its points-to
	 * set is exactly one {@link ConstantKey}, the same one in each. Such a value can't vary the trace key, so it induces no retracing
	 * (#1025, #1109). A computed Python scalar points to the engine's key for its type (wala/ML#1148, wala/ML#1149), not to a constant, so
	 * a value that changes between calls, such as a loop counter, isn't exempt. A context in which the parameter points to nothing isn't
	 * exempt either, since its value there is unknown.
	 * <p>
	 * The constant need only be the same within one trace cache, as {@link #groupNodesByTraceCache} groups the nodes: an instance method
	 * keeps a cache per instance, so instances that each always pass their own constant don't retrace (#1394).
	 *
	 * @param irParamIndex The IR parameter index examined by {@link #inferPrimitiveParameters}.
	 * @param traceCaches The {@link CGNode}s representing this {@link Function}, one per calling context, grouped by the trace cache their
	 *        calls reach.
	 * @param pointerAnalysis The {@link PointerAnalysis} for the given nodes.
	 * @return True iff, in each trace cache, the parameter points to the same single {@link ConstantKey} in every one of its nodes.
	 */
	private static boolean isInvariantPrimitive(int irParamIndex, Collection<Set<CGNode>> traceCaches,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		return traceCaches.stream().allMatch(nodes -> isInvariantPrimitive(irParamIndex, nodes, pointerAnalysis));
	}

	/**
	 * Returns true iff the parameter at the given IR parameter index points to exactly one {@link ConstantKey} in every one of the given
	 * nodes, the same one in each.
	 *
	 * @param irParamIndex The IR parameter index examined by {@link #inferPrimitiveParameters}.
	 * @param nodes The {@link CGNode}s of one trace cache.
	 * @param pointerAnalysis The {@link PointerAnalysis} for the given nodes.
	 * @return True iff the parameter points to the same single {@link ConstantKey} in every one of the given nodes.
	 */
	private static boolean isInvariantPrimitive(int irParamIndex, Set<CGNode> nodes, PointerAnalysis<InstanceKey> pointerAnalysis) {
		InstanceKey constant = null;

		for (CGNode node : nodes) {
			IR ir = node.getIR();

			if (irParamIndex >= ir.getNumberOfParameters())
				return false;

			PointerKey pointerKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, ir.getParameter(irParamIndex));
			OrdinalSet<InstanceKey> pointsToSet = pointerAnalysis.getPointsToSet(pointerKey);

			if (pointsToSet.size() != 1)
				return false;

			InstanceKey instanceKey = pointsToSet.iterator().next();

			if (!(instanceKey instanceof ConstantKey<?>) || constant != null && !constant.equals(instanceKey))
				return false;

			constant = instanceKey;
		}

		return constant != null;
	}

	/**
	 * Returns true iff every call site of this {@link Function} binds the parameter at the given IR parameter index to an argument the
	 * analysis aligns, so that its points-to set holds every value it receives. The supply state of the parameter, as
	 * {@link #isSuppliedAtAnyCallSite} computes it, must be determined at each call site: a starred (unpacked) positional argument at or
	 * before the parameter's slot, unless the call names the parameter by keyword, makes the alignment past it undetermined (wala/ML#751),
	 * and the parameter may then receive a value its points-to set doesn't show, such as a loop index forwarded through {@code *args}. A
	 * call site that can't be examined, a parameter that can't be mapped to a positional {@link Parameter}, and a function with no call
	 * site are undetermined too.
	 *
	 * @param irParamIndex The IR parameter index examined by {@link #inferPrimitiveParameters}.
	 * @param nodes The {@link CGNode}s representing this {@link Function}.
	 * @param callGraph The call graph.
	 * @return True iff the parameter's argument is aligned at every call site, and there is at least one.
	 */
	private boolean isArgumentAlignedAtEveryCallSite(int irParamIndex, Set<CGNode> nodes, CallGraph callGraph) {
		int declarationIndex = irParamIndex - 1;
		List<Parameter> parameters = this.getParameters();

		if (declarationIndex < 0 || declarationIndex >= parameters.size())
			return false;

		Parameter parameter = parameters.get(declarationIndex);

		if (parameter.isKeywordOnly() || parameter.isSelf() || parameter.getIndex() != declarationIndex)
			return false;

		int positionalSlot = parameter.getIndex() + 1;
		boolean sawCallSite = false;

		for (CGNode node : nodes)
			for (CGNode predecessor : Iterator2Iterable.make(callGraph.getPredNodes(node))) {
				IR ir = predecessor.getIR();

				if (ir == null)
					return false;

				for (CallSiteReference site : Iterator2Iterable.make(callGraph.getPossibleSites(predecessor, node)))
					for (SSAAbstractInvokeInstruction instruction : ir.getCalls(site)) {
						if (!(instruction instanceof PythonInvokeInstruction invoke))
							return false;

						sawCallSite = true;

						if (!invoke.getKeywords().contains(parameter.getName()) && hasStarredArgumentAtOrBefore(invoke, positionalSlot))
							return false;
					}
			}

		return sawCallSite;
	}

	/**
	 * Returns true iff the positional parameter at the given IR parameter index is a defaulted parameter that no call site supplies, and so
	 * is exempt from {@link PreconditionFailure#HAS_PRIMITIVE_PARAMETERS}. A defaulted parameter no caller supplies is always the default,
	 * a single constant value, so it induces no retracing and is not the retrace risk the precondition guards against. This is the
	 * supplied-parameter analysis of {@link #inferSuppliedParameters} (#788) applied on the primitive-parameter axis rather than the
	 * input-signature axis (#795). Conservative on ignorance: only {@link Parameter#isSuppliedAtCallSite()} {@code == FALSE} (definitely
	 * not supplied) exempts; {@code null} (undetermined) does not.
	 * <p>
	 * The IR parameter index maps to the positional {@link Parameter} at {@link Parameter#getIndex()} {@code == irParamIndex - 1} (IR slot
	 * 0 is the callable, so slot 1 is the first declared parameter, {@code self} for a method). Keyword-only parameters share the
	 * positional index space and are excluded via {@link Parameter#isKeywordOnly()}; a parameter that cannot be mapped is not exempt.
	 *
	 * @param irParamIndex The IR parameter index examined by {@link #inferPrimitiveParameters}.
	 * @return True iff that parameter is a defaulted, definitely-unsupplied positional parameter.
	 */
	private boolean isDefaultedUnsuppliedPrimitive(int irParamIndex) {
		int declarationIndex = irParamIndex - 1;
		List<Parameter> parameters = this.getParameters();

		if (declarationIndex < 0 || declarationIndex >= parameters.size())
			return false;

		Parameter parameter = parameters.get(declarationIndex);

		return !parameter.isKeywordOnly() && !parameter.isSelf() && parameter.getIndex() == declarationIndex && parameter.hasDefault()
				&& FALSE.equals(parameter.isSuppliedAtCallSite());
	}

	/**
	 * Infer Python side-effects potentially produced by executing this {@link Function}.
	 *
	 * @param mod The ModRef analysis result.
	 * @param callGraph The system {@link CallGraph}.
	 * @param pointerAnalysis The system {@link PointerAnalysis}.
	 * @throws UndeterminablePythonSideEffectsException If this {@link Function}'s representation isn't found in the given
	 *         {@link CallGraph}.
	 * @throws CoreException If resolving this function's {@link MethodReference} fails while looking up its call-graph nodes.
	 */
	public void inferPythonSideEffects(Map<CGNode, OrdinalSet<PointerKey>> mod, CallGraph callGraph,
			PointerAnalysis<InstanceKey> pointerAnalysis) throws UndeterminablePythonSideEffectsException, CoreException {
		// Get the nodes corresponding to this function's declaration. NOTE: There can be multiple nodes for a function declaration under
		// the current representation. It seems that there is a declaration node for each call to the function. Each node has a different
		// calling context.
		Set<CGNode> nodes = this.getNodes(callGraph);

		if (nodes.isEmpty())
			throw new UndeterminablePythonSideEffectsException(this.getMethodReference());

		// Only consider the first node. The calling context shouldn't matter for us right now.
		CGNode cgNode = nodes.iterator().next();

		// Get the locations (pointers) modified by this function.
		OrdinalSet<PointerKey> modSet = mod.get(cgNode);
		LOG.info("Found " + modSet.size() + " original modified location(s).");
		modSet.forEach(pk -> LOG.info("Original modified location: " + pk + "."));

		// Subtract the Keras lazy-`build` protocol contributions.
		Set<PointerKey> modSetLessBuild = this.subtractBuildProtocolContributions(modSet, cgNode, callGraph, pointerAnalysis);

		// Filter out the modified locations.
		Set<PointerKey> filteredModSet = this.filterSideEffects(modSetLessBuild, callGraph, pointerAnalysis);
		LOG.info("Found " + filteredModSet.size() + " filtered modified location(s).");
		filteredModSet.forEach(pk -> LOG.info("Filtered modified location: " + pk + "."));

		// Log the locations we are removing.
		SetView<PointerKey> removed = Sets.difference(Sets.newHashSet(modSet), filteredModSet);
		LOG.info("Removed " + removed.size() + " locations.");
		removed.forEach(pk -> LOG.info("Removed modified location: " + pk + "."));

		if (!filteredModSet.isEmpty()) {
			this.setHasPythonSideEffects(TRUE);
			LOG.info(this + " has side-effects.");
			return;
		}

		this.setHasPythonSideEffects(FALSE);
		LOG.info(this + " does not have side-effects.");
	}

	/**
	 * Infer which parameters are likely tensor parameters.
	 *
	 * @param tensorAnalysis The tensor-type analysis result feeding the per-parameter classification.
	 * @param callGraph The system {@link CallGraph}.
	 * @param builder The call-graph builder, used to resolve definitions referenced by the analysis.
	 * @param monitor Progress monitor signaled while inferring tensor parameters.
	 * @throws Exception If the underlying call-graph, points-to, or AST lookup fails.
	 */
	public void inferTensorParameters(TensorTypeAnalysis tensorAnalysis, CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder,
			IProgressMonitor monitor) throws Exception {
		SubMonitor subMonitor = SubMonitor.convert(monitor, "Infering tensor parameters...", IProgressMonitor.UNKNOWN);
		Set<CGNode> nodes = this.getNodes(callGraph);

		// True iff the function has a self parameter in the first position.
		boolean selfParam = false;

		List<Parameter> params = this.getParameters(); // FIXME: positional only (#108).
		subMonitor.setWorkRemaining(params.size());

		for (Parameter param : params) {
			if (param.isSelf()) {
				selfParam = true;
				subMonitor.worked(1);
				continue; // skip self parameters.
			}

			if (param.classifyAsTensor(tensorAnalysis, nodes, builder, subMonitor.split(IProgressMonitor.UNKNOWN))) {
				this.hasTensorParameter = TRUE;
				subMonitor.worked(1);
				continue; // next parameter.
			}

			subMonitor.worked(1);
		}

		// True if there is only one parameter that is self.
		final boolean onlySelfParam = params.size() == 1 && selfParam;

		// if we haven't yet determined if there's a tensor parameter and there's at least one parameter that's not only self.
		if (this.hasTensorParameter == null && !params.isEmpty() && !onlySelfParam)
			// check a special case where we consider context.
			if (this.getUseSpeculativeAnalysis() && this.hasTensorContext()) {
				this.hasTensorParameter = TRUE;
				this.tensorParameterFromSpeculation = true;
				LOG.info(this + " likely has a tensor parameter due to context.");
				this.addInfo(SPECULATIVE_ANALYSIS, "Used function context to infer parameter tensor types.");
			} else if (nodes.isEmpty())
				// if there are no nodes representing this function, then it most likely isn't called.
				throw new CantInferTensorParametersException("Can't infer tensor parameters for " + this + " without a call graph node.");
			else if (params.stream().anyMatch(p -> p.getTensorClassificationBasis() == TensorClassificationBasis.INCOMPLETE_CONTAINER))
				// A parameter receives a container that may hold a tensor under a key the analysis doesn't list, and nothing else says the
				// function has a tensor parameter, so whether it has one is unknown (#1223).
				throw new CantInferTensorParametersException("Can't infer tensor parameters for " + this
						+ ": a parameter receives a container that may hold elements the analysis does not list.");

		if (this.hasTensorParameter == null) {
			this.hasTensorParameter = FALSE;
			LOG.info(this + " does not likely have a tensor parameter.");
		}

		subMonitor.done();
	}

	/**
	 * Determines, for each defaulted parameter, whether any call site supplies an argument for it, caching the answer on the
	 * {@link Parameter} for {@link #computeInputSignature()} to read (#787).
	 * <p>
	 * A defaulted non-tensor parameter can be omitted from an inferred {@code input_signature}, because TensorFlow requires a
	 * {@code TensorSpec} per <em>required</em> argument rather than per argument. Omitting it changes the hybridized function's arity,
	 * though: the function then accepts exactly the arguments the signature names, so a call site that supplied the parameter would start
	 * raising a {@code TypeError}. The omission is therefore behavior-preserving only when no call site supplies it, which is a
	 * whole-program question rather than a syntactic one.
	 * <p>
	 * This analysis walks the call graph in the caller direction, where most others ask what a function's body reaches. Two wrinkles follow
	 * from that:
	 * <ul>
	 * <li><b>Trampolines.</b> Ariadne interposes a synthesized trampoline between a caller and an instance method to bind {@code self}, so
	 * a method's predecessors are trampolines rather than user code. The trampoline forwards the originating call's arguments verbatim, so
	 * the arity is preserved at the forwarded invoke and no second hop is needed.
	 * <li><b>Shared trampolines.</b> Through Ariadne 0.52.33, trampolines were cached per {@code (receiver, total argument count)}, summing
	 * positional and keyword arguments, so {@code f(x, False)} and {@code f(x, training=False)} could share one body shaped by whichever
	 * was seen first (wala/ML#740, fixed in 0.52.34 by keying on the receiver, the positional count, and the keyword-name set). The bundled
	 * version predates the fix, and the collision costs precision rather than correctness here either way: both colliding shapes mean an
	 * argument beyond the minimum was supplied, so the check reports "supplied" for both and can only over-block. The fix changes nothing
	 * this relies on; it makes the keyword names exact.
	 * </ul>
	 * Ignorance is recorded as {@code null} rather than {@code FALSE}: no call-graph node, an unresolvable predecessor, or a non-Python
	 * invoke all leave the parameter un-omittable, matching how every other axis of the reduction treats absent evidence.
	 * <p>
	 * A parameter some call site supplies is also asked whether every such call passes its default as a literal, in which case those
	 * arguments can be deleted and the parameter omitted after all ({@link SuppliedDefaultDeletion}, #1323).
	 *
	 * @param callGraph The call graph to query for this function's callers.
	 * @param modules The modules whose calls may be edited, by the absolute path of their file.
	 * @param monitor Progress monitor for the sub-work.
	 * @throws CoreException If the call-graph node lookup fails.
	 */
	public void inferSuppliedParameters(CallGraph callGraph, Map<String, SuppliedDefaultDeletion.SourceModule> modules,
			IProgressMonitor monitor) throws CoreException {
		List<Parameter> parameters = this.getParameters();
		SubMonitor subMonitor = SubMonitor.convert(monitor, "Inferring supplied parameters...", parameters.size());

		// Only a defaulted parameter can ever be omitted, so only it needs the question asked.
		List<Parameter> defaulted = parameters.stream().filter(p -> !p.isSelf()).filter(Parameter::hasDefault).toList();

		if (defaulted.isEmpty()) {
			subMonitor.done();
			return;
		}

		Set<CGNode> nodes = this.getNodes(callGraph);

		if (nodes.isEmpty()) {
			// No node means no observable call site, which is ignorance rather than evidence of absence. Leave the cache null.
			LOG.info("Can't determine supplied parameters for " + this + " without a call graph node.");
			subMonitor.done();
			return;
		}

		for (Parameter parameter : defaulted) {
			parameter.setSuppliedAtCallSite(this.isSuppliedAtAnyCallSite(parameter, nodes, callGraph));
			LOG.info("Parameter " + parameter + " supplied at a call site: " + parameter.isSuppliedAtCallSite() + ".");

			if (TRUE.equals(parameter.isSuppliedAtCallSite())) {
				SuppliedDefaultDeletion.Result deletion = SuppliedDefaultDeletion.compute(this, parameter, nodes, callGraph, modules);
				parameter.setSuppliedDefaultDeletion(deletion);
				LOG.info("Parameter " + parameter + " is passed only its default: "
						+ (deletion.applies() ? "yes, at " + deletion.deletions().size() + " call(s)" : "no, " + deletion.decline()) + ".");
			}
			subMonitor.worked(1);
		}

		subMonitor.done();
	}

	/**
	 * Returns whether any call site of this function supplies an argument for the given parameter.
	 *
	 * @param parameter The parameter in question; assumed non-{@code self}.
	 * @param nodes The call-graph nodes of this function.
	 * @param callGraph The call graph.
	 * @return {@code TRUE} if some call site supplies it, {@code FALSE} if every reachable call site omits it, or {@code null} if any call
	 *         site could not be examined or an unpacked positional argument made its alignment undetermined (wala/ML#751). See
	 *         {@link #inferSuppliedParameters} for why ignorance is {@code null}.
	 */
	private Boolean isSuppliedAtAnyCallSite(Parameter parameter, Set<CGNode> nodes, CallGraph callGraph) {
		String name = parameter.getName();

		// The callee occupies positional slot 0 of the invoke, so the parameter at declaration index i (self at 0) is the invoke's
		// positional argument i + 1. This is the same off-by-one `tensorAnalysisIncludesParameterContainer` applies as `paramInx + 1`.
		int positionalSlot = parameter.getIndex() + 1;

		boolean sawCallSite = false;
		boolean sawIndeterminate = false;

		for (CGNode node : nodes)
			for (CGNode predecessor : Iterator2Iterable.make(callGraph.getPredNodes(node))) {
				IR ir = predecessor.getIR();

				if (ir == null) {
					LOG.warn("No IR for predecessor: " + predecessor + " of: " + this + ".");
					return null;
				}

				for (CallSiteReference site : Iterator2Iterable.make(callGraph.getPossibleSites(predecessor, node)))
					for (SSAAbstractInvokeInstruction instruction : ir.getCalls(site)) {
						if (!(instruction instanceof PythonInvokeInstruction invoke)) {
							LOG.warn("Not expecting a non-Python invoke: " + instruction + " calling: " + this + ".");
							return null;
						}

						sawCallSite = true;

						// A keyword argument supplies the parameter regardless of positional layout.
						if (invoke.getKeywords().contains(name))
							return TRUE;

						// A starred (unpacked) positional argument at or before the parameter's slot collapses a
						// statically-unknown number of arguments into one slot, so the positional alignment past it is unreliable:
						// the parameter may or may not be supplied by the unpack (wala/ML#751). Treat this call site as undetermined
						// rather than concluding it omits the parameter.
						if (hasStarredArgumentAtOrBefore(invoke, positionalSlot)) {
							sawIndeterminate = true;
							continue;
						}

						// No unpack precedes the slot, so the positional count is exact: the parameter is supplied iff a positional
						// argument occupies its slot.
						if (invoke.getNumberOfPositionalParameters() > positionalSlot)
							return TRUE;
					}
			}

		// TRUE (returned above) means some call site definitely supplies it. Absent that, a call site whose alignment an unpack made
		// unreliable leaves the answer undetermined; every reachable call site definitely omitting it is FALSE; and no call site at all
		// is ignorance, not absence.
		if (!sawCallSite || sawIndeterminate)
			return null;

		return FALSE;
	}

	/**
	 * Returns whether {@code invoke} has a starred (unpacked) positional argument at or before {@code positionalSlot}, past which the
	 * positional-to-parameter alignment is unreliable because an unpack collapses a statically-unknown number of arguments into one slot
	 * (wala/ML#751).
	 *
	 * @param invoke The call.
	 * @param positionalSlot The invoke positional slot of the parameter in question.
	 * @return True iff a starred positional argument occupies a slot at or before {@code positionalSlot}.
	 */
	private static boolean hasStarredArgumentAtOrBefore(PythonInvokeInstruction invoke, int positionalSlot) {
		for (int starredPosition : invoke.getStarredPositions())
			if (starredPosition <= positionalSlot)
				return true;

		return false;
	}

	/**
	 * The name the analysis gives a mapping unpack ({@code **d}) among a call's keywords: the front end names it by the absent keyword
	 * name, which the translator turns into the string {@code "null"}. A convention rather than a published flag, so
	 * {@code testVariableKeywordParameterCallSites} pins it until the analysis publishes one (https://github.com/wala/ML/issues/1579), and
	 * since a keyword written {@code null=} carries the same name, it is always taken for an unpack, even beside a parameter named
	 * {@code null}: the conflation can only over-withhold.
	 */
	private static final String MAPPING_UNPACK_KEYWORD = "null";

	/**
	 * Determines whether a keyword argument can reach this function's rest-keyword ({@code **kwargs}) parameter, storing the result for
	 * {@link #mayReceiveVariableKeywordArgument()} (#1397). An {@code input_signature} fixes the arguments a function accepts, so that
	 * parameter stops absorbing keywords and a call passing one raises where it used to succeed. Keras passes {@code training} to a layer's
	 * {@code call} from outside the analyzed program, so a Keras {@code call} override always counts. Any other function's callers are all
	 * in the program, and their call sites settle it. Must run after {@link #computeExtendsKerasCallableClass(CallGraph)}, which
	 * {@link #isKerasCallOverride()} reads.
	 *
	 * @param callGraph The call graph to query for this function's callers.
	 * @throws CoreException If the call-graph node lookup fails.
	 */
	public void inferKeywordReachingVariableKeywordParameter(CallGraph callGraph) throws CoreException {
		if (!this.hasVariableKeywordParameter())
			return;

		if (this.isKerasCallOverride()) {
			this.keywordReachesVariableKeywordParameter = TRUE;
			return;
		}

		if (this.mayDeclarePositionalOnlyParameter()) {
			// A keyword naming a positional-only parameter lands in the rest-keyword one, but the parser drops the marker, so call sites
			// can't settle it. Leave the cache null.
			LOG.info("Can't determine whether a keyword reaches the rest-keyword parameter of " + this
					+ ", which may declare positional-only parameters.");
			return;
		}

		Set<CGNode> nodes = this.getNodes(callGraph);

		if (nodes.isEmpty()) {
			// No node means no observable call site, which is ignorance rather than evidence of absence. Leave the cache null.
			LOG.info("Can't determine whether a keyword reaches the rest-keyword parameter of " + this + " without a call graph node.");
			return;
		}

		this.keywordReachesVariableKeywordParameter = this.isVariableKeywordArgumentPassed(nodes, callGraph);
		LOG.info("A keyword reaches the rest-keyword parameter of " + this + ": " + this.keywordReachesVariableKeywordParameter + ".");
	}

	/**
	 * Returns whether this function's header may declare positional-only parameters, that is, whether it contains a {@code /}. The parser
	 * accepts the marker but keeps no trace of it, so a parameter before it reads like one a keyword can name, while at run time a keyword
	 * of that name lands in the rest-keyword parameter. Any {@code /} between the function's name and its body counts, including one in a
	 * default value, an annotation or a comment, which can only over-withhold. The analysis builds no call-graph node for such a function
	 * today (https://github.com/wala/ML/issues/1580), so this guard takes over once it does.
	 *
	 * @return {@code true} if the header contains a {@code /} or can't be read.
	 */
	private boolean mayDeclarePositionalOnlyParameter() {
		FunctionDef def = this.getFunctionDefinition().getFunctionDef();
		IDocument document = this.getContainingDocument();

		try {
			int start = document.getLineOffset(def.name.beginLine - 1) + def.name.beginColumn - 1;
			stmtType first = def.body[0];
			int end = document.getLineOffset(first.beginLine - 1) + first.beginColumn - 1;
			return document.get(start, end - start).indexOf('/') >= 0;
		} catch (BadLocationException e) {
			LOG.warn("Can't read the header of " + this + ".", e);
			return true;
		}
	}

	/**
	 * Returns whether any call site of this function passes a keyword argument that no named parameter takes, or unpacks a mapping into the
	 * call, either of which lands in the rest-keyword parameter. The caller walk is that of {@link #isSuppliedAtAnyCallSite}, whose
	 * documentation explains why a method's trampoline stands in for its caller.
	 *
	 * @param nodes The call-graph nodes of this function.
	 * @param callGraph The call graph.
	 * @return {@code TRUE} if some call site passes such a keyword, {@code FALSE} if every reachable call site was examined and none does,
	 *         or {@code null} if no call site was seen or one could not be examined.
	 */
	private Boolean isVariableKeywordArgumentPassed(Set<CGNode> nodes, CallGraph callGraph) {
		Set<String> names = this.getParameters().stream().map(Parameter::getName).collect(Collectors.toSet());
		boolean sawCallSite = false;

		for (CGNode node : nodes)
			for (CGNode predecessor : Iterator2Iterable.make(callGraph.getPredNodes(node))) {
				IR ir = predecessor.getIR();

				if (ir == null) {
					LOG.warn("No IR for predecessor: " + predecessor + " of: " + this + ".");
					return null;
				}

				for (CallSiteReference site : Iterator2Iterable.make(callGraph.getPossibleSites(predecessor, node)))
					for (SSAAbstractInvokeInstruction instruction : ir.getCalls(site)) {
						if (!(instruction instanceof PythonInvokeInstruction invoke)) {
							LOG.warn("Not expecting a non-Python invoke: " + instruction + " calling: " + this + ".");
							return null;
						}

						sawCallSite = true;

						for (String keyword : invoke.getKeywords())
							// TODO: Read a mapping unpack off a published accessor rather than off its name (wala/ML#1579).
							if (MAPPING_UNPACK_KEYWORD.equals(keyword) || !names.contains(keyword))
								return TRUE;
					}
			}

		// No call site at all is ignorance, not absence.
		return sawCallSite ? FALSE : null;
	}

	/**
	 * Computes, for each non-{@code self} parameter, the kinds of argument its reachable call sites pass, storing the result for the
	 * supplied-signature adjudication (issue 808). A dtype disagreement with a supplied signature behaves differently by argument kind: a
	 * tensor of the wrong dtype raises, while a NumPy array is silently cast to the declared dtype. A call site whose argument cannot be
	 * aligned with the parameter (an unpacked positional argument at or before its slot), or whose caller has no IR, contributes
	 * {@link ArgumentKind#UNKNOWN}; a call site that omits the parameter contributes nothing. When the function has no call-graph node, the
	 * result is left {@code null}.
	 *
	 * @param callGraph The call graph.
	 * @param pointerAnalysis The pointer analysis.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their producing-library origins (see
	 *        {@link Util#computeTensorTypedOrigins}).
	 */
	public void computeArgumentKinds(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		Set<CGNode> nodes;

		try {
			nodes = this.getNodes(callGraph);
		} catch (CoreException e) {
			LOG.warn("Can't determine the argument kinds of " + this + ".", e);
			return;
		}

		if (nodes.isEmpty()) {
			LOG.info("Can't determine the argument kinds of " + this + " without a call graph node.");
			return;
		}

		Map<Parameter, Set<ArgumentKind>> kinds = new HashMap<>();

		for (Parameter parameter : this.getParameters())
			if (!parameter.isSelf())
				kinds.put(parameter, argumentKinds(parameter, nodes, callGraph, pointerAnalysis, tensorTypedKeys));

		this.argumentKinds = kinds;
	}

	/**
	 * The kinds of argument the reachable call sites of {@code nodes} pass for {@code parameter}. A call site whose argument cannot be
	 * aligned with the parameter (an unpacked positional argument at or before its slot), or whose caller has no IR, contributes
	 * {@link ArgumentKind#UNKNOWN}; a call site that omits the parameter contributes nothing.
	 *
	 * @param parameter The parameter, which is not {@code self}.
	 * @param nodes The call-graph nodes of the function declaring it.
	 * @param callGraph The call graph.
	 * @param pointerAnalysis The pointer analysis.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their producing-library origins (see
	 *        {@link Util#computeTensorTypedOrigins}).
	 * @return The kinds of argument passed for {@code parameter}.
	 */
	private static Set<ArgumentKind> argumentKinds(Parameter parameter, Set<CGNode> nodes, CallGraph callGraph,
			PointerAnalysis<InstanceKey> pointerAnalysis, Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		// The callee occupies positional slot 0 of the invoke, so the parameter at declaration index i (self at 0) is the invoke's
		// positional argument i + 1, as in `isSuppliedAtAnyCallSite`.
		int positionalSlot = parameter.getIndex() + 1;
		Set<ArgumentKind> parameterKinds = EnumSet.noneOf(ArgumentKind.class);

		for (CGNode node : nodes)
			for (CGNode predecessor : Iterator2Iterable.make(callGraph.getPredNodes(node))) {
				IR ir = predecessor.getIR();

				if (ir == null) {
					parameterKinds.add(ArgumentKind.UNKNOWN);
					continue;
				}

				for (CallSiteReference site : Iterator2Iterable.make(callGraph.getPossibleSites(predecessor, node)))
					for (SSAAbstractInvokeInstruction instruction : ir.getCalls(site)) {
						if (!(instruction instanceof PythonInvokeInstruction invoke)
								|| hasStarredArgumentAtOrBefore(invoke, positionalSlot)) {
							parameterKinds.add(ArgumentKind.UNKNOWN);
							continue;
						}

						int use;

						if (invoke.getKeywords().contains(parameter.getName()))
							use = invoke.getUse(parameter.getName());
						else if (invoke.getNumberOfPositionalParameters() > positionalSlot)
							use = invoke.getUse(positionalSlot);
						else
							continue; // This call site omits the parameter.

						PointerKey argumentKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(predecessor, use);
						parameterKinds.add(argumentKind(tensorTypedKeys.get(argumentKey)));
					}
			}

		return parameterKinds;
	}

	/**
	 * Computes whether this function is part of an interface the program exports (issue 808): its own object, or a {@code tf.function}
	 * wrapping it, is exported as a function, or is stored on an object exported whole, as a method of the object's class hierarchy or as
	 * an attribute. The function's own object has the type of its declaring-class reference.
	 *
	 * @param exportAnalysis The program's exports.
	 */
	public void computeExported(ExportAnalysis exportAnalysis) {
		TypeReference functionType;

		try {
			functionType = this.getDeclaringClass();
		} catch (CoreException e) {
			LOG.warn("Can't determine whether " + this + " is exported.", e);
			return;
		}

		this.exported = exportAnalysis.isExported(functionType);
		LOG.info(this + (this.exported == null ? " may be" : this.exported ? " is" : " is not") + " part of an exported interface.");
	}

	/**
	 * Classifies an argument by the producing-library origins of its tensor type, disregarding annotation origins, which name no producing
	 * library ({@link Util#producerOrigins}). A value produced only by TensorFlow is a tensor, and one produced only by NumPy is an array.
	 * A value the analysis does not type as a tensor, one with no origin evidence, a parameter passed through from the caller, and a value
	 * of mixed provenance are undecided.
	 *
	 * @param origins The argument's origins, or {@code null} when it is not tensor-typed.
	 * @return The argument's kind.
	 */
	private static ArgumentKind argumentKind(Set<TensorOrigin> origins) {
		if (origins == null)
			return ArgumentKind.UNKNOWN;

		Set<TensorOrigin> producers = Util.producerOrigins(origins);

		if (producers.equals(EnumSet.of(TensorOrigin.TENSORFLOW)))
			return ArgumentKind.TENSOR;

		if (producers.equals(EnumSet.of(TensorOrigin.NUMPY)))
			return ArgumentKind.NUMPY;

		return ArgumentKind.UNKNOWN;
	}

	/**
	 * Infers the input signature of this function: an ordered tuple of {@link TensorType}s, one per non-{@code self} parameter the
	 * tensor-type analysis associated with at least one tensor type. Mirrors the no-argument pattern of {@link #getHasTensorParameter}: the
	 * values are computed during {@link #inferTensorParameters} (which caches per-parameter tensor types on each {@link Parameter}), and
	 * this method reads those cached values.
	 * <p>
	 * A function whose tensor-parameter verdict came from speculative context analysis is blocked up front with
	 * {@link InferenceResult.AbsenceReason#SPECULATIVE_TENSOR_PARAMETER} and a single function-level INFO, before the per-parameter
	 * dispatch runs: context names no particular parameter and carries no shape or dtype evidence (#783).
	 * <p>
	 * Otherwise, for each non-{@code self} parameter, this method dispatches on {@link Parameter#isTensor()} into three categories:
	 * <ul>
	 * <li>Truly non-tensor ({@code isTensor() != TRUE}): drop the signature and emit a per-parameter INFO suggesting the source-side
	 * recovery (annotate as {@code tf.Tensor} and wrap call sites with {@code tf.constant(...)}). The tool does not synthesize a
	 * {@link TensorType} for the parameter because wrapping a Python primitive as a tensor changes AutoGraph's rewrite of Python control
	 * flow over the parameter. The exception is a required parameter of a function exported as a SavedModel signature, whose export traces
	 * it under a signature anyway: one receiving Python scalars that TensorFlow converts to one dtype is specified as a scalar of that
	 * dtype, and any other blocks with the reason {@link #scalarAbsenceReason} gives (issue 1352).
	 * <li>Tensor-classified by type hint or container detection but no conforming Phase 2 entry
	 * ({@code isTensor() && getConformingTensorTypes().isEmpty()}, which a parameter whose every observed type came from an
	 * expected-failure call site also reaches): the two ways to land here now diverge (#781). A container
	 * ({@link Parameter#isTensorContainer()} {@code == TRUE}) whose element types were surfaced
	 * ({@link Parameter#getContainerElementTypes()}) reduces each position through {@link #inferSpec} and contributes a
	 * {@link InputSignature.Sequence} entry; a container of an unmodeled form blocks with
	 * {@link InferenceResult.AbsenceReason#TENSOR_CONTAINER_UNSUPPORTED}, and disagreeing sequence lengths block with
	 * {@link InferenceResult.AbsenceReason#HETEROGENEOUS_ARITY}. A type hint carries no dtype at all, and since an input signature admits
	 * no dtype-⊤ (#494), there is nothing to synthesize; it blocks with a per-parameter INFO and no follow-up to cite.
	 * <li>Phase-2 hit ({@code isTensor() && !getConformingTensorTypes().isEmpty()}): reduce the conforming set via {@link #inferSpec} and
	 * add the reduced spec to the signature.
	 * </ul>
	 * Current scope: a single tensor type per parameter, with concrete dtype and concrete shape. Multi-context (#507) and other
	 * non-concrete cases (#494) yield an {@link InferenceResult.Absent} carrying the blocking {@link InferenceResult.AbsenceReason} pending
	 * future PRs that extend {@link #inferSpec}.
	 * <p>
	 * The result is memoized: the per-parameter INFOs emitted as a side effect are added at most once even though several call sites
	 * (precondition checking, import injection, and the transform paths) request the signature within a single pass.
	 *
	 * @return An {@link InferenceResult.Inferred} carrying the signature, or an {@link InferenceResult.Absent} carrying the first blocking
	 *         {@link InferenceResult.AbsenceReason} when a parameter cannot be reduced to a concrete spec.
	 * @throws IllegalStateException If this function has no non-{@code self} parameter (it is parameterless or {@code self}-only). A
	 *         non-tensor parameter does not trigger this—it yields an {@link InferenceResult.Absent}. Every refactoring call site is gated
	 *         on {@link #getHasTensorParameter}, so the throw signals a direct, unguarded misuse rather than a normal "nothing to infer"
	 *         outcome.
	 */
	public InferenceResult inferInputSignature() {
		if (this.inferredInputSignature == null)
			this.inferredInputSignature = this.computeInputSignature();

		return this.inferredInputSignature;
	}

	/**
	 * Returns the memoized inferred input signature without triggering its computation. Unlike {@link #inferInputSignature()}, this never
	 * runs inference (and so never emits the per-parameter INFOs): it reports only what a prior call already computed during analysis or
	 * transformation. Returns {@link Optional#empty} both when inference was never requested for this function and when it was requested
	 * but blocked. Intended for read-only reporting (e.g. the evaluator) that must not perturb the function's status.
	 *
	 * @return The memoized inferred signature, or {@link Optional#empty} if it was not computed or did not reduce to one.
	 */
	public Optional<InputSignature> getInferredInputSignature() {
		return this.inferredInputSignature == null ? Optional.empty() : this.inferredInputSignature.signature();
	}

	/**
	 * Returns the reason a signature was not inferred, from the memoized result, without triggering inference. The side-effect-free
	 * counterpart of {@link #getInferredInputSignature()}: {@link Optional#empty} both when inference was never requested and when it
	 * succeeded; present only when a prior call computed an {@link InferenceResult.Absent}. Intended for read-only reporting (e.g. the
	 * evaluator) that must not perturb the function's status.
	 *
	 * @return The memoized absence reason, or {@link Optional#empty} if inference was not computed or did produce a signature.
	 */
	public Optional<AbsenceReason> getInferredInputSignatureAbsenceReason() {
		return this.inferredInputSignature == null ? Optional.empty() : this.inferredInputSignature.absenceReason();
	}

	/**
	 * Returns every blocking {@link InferenceResult.AbsenceReason} of each parameter that prevented input-signature inference, in parameter
	 * declaration order, from the memoized result without triggering inference. Where {@link #getInferredInputSignatureAbsenceReason()}
	 * collapses the function to its first blocking reason, this surfaces every blocking parameter so a consumer can report per-parameter
	 * attribution (#654), and every reason that holds for each, as every failed precondition of a function is reported rather than only the
	 * first. A parameter's reasons are in the order the dispatch found them, which is not the declaration order of
	 * {@link InferenceResult.AbsenceReason}; the first is the one reported before a parameter could carry several, so the first reason of
	 * the first parameter is the function's {@link InferenceResult.Absent} reason. Empty when inference was never run, when it produced a
	 * signature, and when it was blocked at the function level by {@link InferenceResult.AbsenceReason#SPECULATIVE_TENSOR_PARAMETER}, since
	 * no parameter is the blocker in that case.
	 *
	 * @return An unmodifiable map from each blocking {@link Parameter} to its non-empty, unmodifiable, ordered set of
	 *         {@link InferenceResult.AbsenceReason}s, in declaration order.
	 */
	public Map<Parameter, Set<AbsenceReason>> getBlockingParameterReasons() {
		return Collections.unmodifiableMap(this.blockingParameterReasons);
	}

	/**
	 * Records {@code reason} as one of {@code param}'s blocking reasons, after any already recorded for it. A set in insertion order rather
	 * than an {@link EnumSet}: the dispatch does not meet the reasons in {@link AbsenceReason}'s declaration order, and the first one met
	 * is the parameter's primary reason.
	 *
	 * @param blocking The per-parameter blocking reasons being collected.
	 * @param param The blocking parameter.
	 * @param reason One reason it blocks.
	 */
	private static void addBlockingReason(Map<Parameter, Set<AbsenceReason>> blocking, Parameter param, AbsenceReason reason) {
		blocking.computeIfAbsent(param, p -> new LinkedHashSet<>()).add(reason);
	}

	/**
	 * Computes the inferred input signature. Always recomputes; {@link #inferInputSignature()} memoizes the result. Emits the recovery
	 * INFOs as a side effect: one function-level INFO on the speculative short-circuit, otherwise one per reason of each blocking
	 * parameter. The {@link InferenceResult.Absent} result carries the <em>first</em> blocking {@link InferenceResult.AbsenceReason}
	 * encountered, but the loop still runs to completion so every blocking parameter surfaces its INFOs in one pass.
	 *
	 * @return The {@link InferenceResult}. See {@link #inferInputSignature()} for the contract, including the no-non-self-parameter throw.
	 */
	private InferenceResult computeInputSignature() {
		/*
		 * The function-level tensor-parameter verdict came from context, not from any parameter. Speculation fires only when no parameter
		 * classified, so every parameter's `isTensor()` is FALSE with an empty `getTensorTypes()`, and the dispatch below would report
		 * NON_TENSOR_PARAMETER for each one. That contradicts the SPECULATIVE_ANALYSIS INFO this same pass emitted, and its recovery advice
		 * points at code the tool just judged tensor-typed by context. Speculation fires precisely because Ariadne could not type the
		 * parameter, so the likely cause is analysis incompleteness rather than a genuinely non-tensor parameter. Report the honest reason
		 * once instead. Verdict-neutral: the dispatch is already guaranteed to return `Absent` here (#783).
		 */
		/*
		 * An `input_signature` fixes what the function accepts, so a rest-keyword slot stops absorbing anything and a caller passing a
		 * keyword raises where it used to succeed (#902). Keras is that caller for a layer, since it reads `call`'s declaration and passes
		 * `training` precisely because `**kwargs` says it may. Any other function's callers are in the analyzed program, so its call sites
		 * decide: the specification is withheld only when one passes a keyword no named parameter takes, or unpacks a mapping, or when they
		 * could not all be examined (#1397). Decided here rather than per parameter, since the slot names no parameter of its own. The
		 * function still converts with a bare decorator; only the specification is withheld.
		 */
		if (this.mayReceiveVariableKeywordArgument()) {
			this.addInfo(INPUT_SIGNATURE_INFERENCE,
					"`" + this + "` declares a `**kwargs` parameter that a keyword argument may reach. An input signature fixes the "
							+ "arguments the function accepts, so that parameter would stop absorbing keyword arguments and a call passing "
							+ "one would fail. For a Keras layer that call comes from Keras itself, which passes `training`; otherwise a "
							+ "caller passes a keyword no named parameter takes or unpacks a mapping, or not every caller could be "
							+ "examined. Input-signature inference is dropped and the function is hybridized with a bare decorator.");
			return new InferenceResult.Absent(AbsenceReason.VARIABLE_KEYWORD_PARAMETER);
		}

		// `tf.function` traces the callable an intervening decorator returns, and the analysis types the definition's parameters, which
		// see only what that decorator passes on. A signature read off them may reject the decorated function's own callers (#1046).
		if (this.hasInterveningDecorator()) {
			this.addInfo(INPUT_SIGNATURE_INFERENCE,
					"`" + this + "` has a decorator between `@tf.function` and its definition, so `tf.function` traces the callable that "
							+ "decorator returns, whose arguments the definition's parameters do not describe. Input-signature inference "
							+ "is dropped.");
			return new InferenceResult.Absent(AbsenceReason.INTERVENING_DECORATOR);
		}

		if (this.tensorParameterFromSpeculation) {
			this.addInfo(INPUT_SIGNATURE_INFERENCE,
					"`" + this + "` is classified as having a tensor parameter from its context rather than from any particular parameter, "
							+ "so no shape or dtype evidence is available and input-signature inference is dropped.");
			return new InferenceResult.Absent(AbsenceReason.SPECULATIVE_TENSOR_PARAMETER);
		}

		List<Parameter> nonSelfParameters = this.getParameters().stream().filter(p -> !p.isSelf()).toList();

		// Keyed by parameter rather than a bare list: the suffix rule below needs each spec's declaration position.
		Map<Parameter, InputSignature.SpecEntry> specByParameter = new LinkedHashMap<>();
		Map<Parameter, Set<AbsenceReason>> blocking = new LinkedHashMap<>();

		// Defaulted, non-tensor, and supplied by no call site, so omittable from the signature entirely. Provisional until the suffix rule
		// runs: a parameter is only genuinely omittable if nothing after it needs a spec.
		Set<Parameter> omittable = new LinkedHashSet<>();

		// The omittable parameters that some call supplies with exactly its default, whose arguments are deleted if they stay omitted.
		Set<Parameter> deletedDefaults = new LinkedHashSet<>();

		/*
		 * Every reason that holds for a parameter is recorded, as every failed precondition of a function is, but a check runs only while
		 * its premise stands. Each `continue` after a block below says why the later checks are or are not reached. The two checks after
		 * the loop (a declared failure the signature would reject, and the suffix rule) apply only to a parameter that did not block here,
		 * one needing its spec and the other an omittable parameter, so neither adds a second reason. The first reason recorded for each
		 * parameter is the one recorded before a parameter could carry several, so the function-level reason is unchanged.
		 */
		for (Parameter param : nonSelfParameters) {
			/*
			 * A container reaching this parameter holds an element no `TensorSpec` admits, Python `None` being the case this covers. A
			 * specification is a universal claim over the values that arrive, so one such member defeats it regardless of how many
			 * legitimate tensor members sit beside it, and regardless of whether the branch that would supply a tensor ever runs. Asked
			 * before the tensor classification below, because the parameter IS a tensor container by that classification and would
			 * otherwise reduce to a specification whose leading position cannot match the call it was derived from (wala/ML#867).
			 */
			if (param.holdsUnrepresentableContainerElement()) {
				this.addInfo(INPUT_SIGNATURE_INFERENCE,
						"A container reaching parameter `" + param.getName() + "` of `" + this + "` holds an element that is not a "
								+ "tensor, so no specification can describe what arrives; input-signature inference is dropped and the "
								+ "function is hybridized with a bare decorator.");
				addBlockingReason(blocking, param, AbsenceReason.WITHHELD_UNREPRESENTABLE_CONTAINER_ELEMENT);
				// Not reached: every later check reduces the tensors that arrive to a spec, and what arrives is not only tensors, so a
				// reason or spec they derived would describe a value that never arrives alone.
				continue;
			}

			Boolean classified = param.isTensor();
			if (classified == null || !classified) {
				/*
				 * Category (a): not tensor-typed. TensorFlow requires a `TensorSpec` per *required* argument rather than per argument, so a
				 * parameter declaring a default may be omittable instead of blocking (#787). Ask that first; only a required parameter is
				 * unconditionally fatal.
				 */
				if (param.hasDefault()) {
					// Keras supplies `training`/`mask` to a `call` override through `Layer.__call__` on every invocation, from
					// outside the analyzed program, so a call-site examination cannot see the supplier: omitting the parameter cuts
					// the hybridized function's arity below what the dispatch passes, and the first call raises (#881). The gate is
					// local to this reduction rather than folded into `isSuppliedAtCallSite`, whose other consumer (the #795
					// star-arg exemption) must keep treating a source-unsupplied parameter as bound to its default.
					if (KERAS_FRAMEWORK_SUPPLIED_PARAMETER_NAMES.contains(param.getName()) && this.isKerasCallOverride()) {
						this.addInfo(INPUT_SIGNATURE_INFERENCE,
								"Parameter `" + param.getName() + "` of `" + this + "` is supplied by Keras itself on every "
										+ "invocation, so it cannot be left out of an input signature, and being non-tensor it has "
										+ "no spec; input-signature inference is dropped.");
						addBlockingReason(blocking, param, AbsenceReason.DEFAULTED_PARAMETER_SUPPLIED);
						// Not reached: every later check reads tensor evidence, which a non-tensor parameter does not have.
						continue;
					}

					Boolean supplied = param.isSuppliedAtCallSite();

					if (supplied != null && !supplied) {
						// Provisionally omittable. No INFO yet: the suffix rule may still block it, and only one of the two outcomes
						// should reach the user.
						omittable.add(param);
						continue;
					}

					// Supplied, but every supplying call passes exactly the default as a literal: deleting those arguments leaves the
					// calls meaning what they did and the parameter supplied by none, so it is omittable after all. Provisional like any
					// omittable parameter, and the deletions are kept only if the suffix rule keeps it (#1323).
					SuppliedDefaultDeletion.Result deletion = param.getSuppliedDefaultDeletion();

					if (TRUE.equals(supplied) && deletion != null && deletion.applies()) {
						omittable.add(param);
						deletedDefaults.add(param);
						continue;
					}

					// Supplied somewhere, or the call sites could not be examined. Omitting it would cut the hybridized function's arity
					// below what a caller passes, so it must be covered, and no spec exists for it. `null` lands here deliberately:
					// ignorance is not evidence of absence.
					this.addInfo(INPUT_SIGNATURE_INFERENCE,
							"Parameter `" + param.getName() + "` of `" + this + "` has a default value but is passed explicitly by at "
									+ "least one caller, so it cannot be left out of an input signature, and being non-tensor it has no "
									+ "spec; input-signature inference is dropped. Removing the argument from those call sites, so the "
									+ "default always applies, would let the parameter be omitted."
									+ (deletion == null || deletion.applies() ? ""
											: " The tool removes such arguments itself only when every one equals the default; here "
													+ deletion.decline() + "."));
					addBlockingReason(blocking, param, AbsenceReason.DEFAULTED_PARAMETER_SUPPLIED);
					// Not reached, as for the Keras-supplied case above.
					continue;
				}

				if (param.getTensorClassificationBasis() == TensorClassificationBasis.INCOMPLETE_CONTAINER) {
					// Required, and whether it is a tensor is unknown (#1223), so the source-side suggestion below would be a guess.
					this.addInfo(INPUT_SIGNATURE_INFERENCE,
							"Whether parameter `" + param.getName() + "` of `" + this + "` is tensor-typed can't be determined: it "
									+ "receives a container that may hold elements the analysis does not list. It prevents "
									+ "input-signature inference.");
					addBlockingReason(blocking, param, AbsenceReason.NON_TENSOR_PARAMETER);
					// Not reached, as for the non-tensor case below.
					continue;
				}

				// Required and non-tensor, in a function exported as a SavedModel signature (issue 1352). The export already traces the
				// function under a signature, so its body runs on tensors there whatever the callers pass, and AutoGraph rewrites its
				// Python control flow over them regardless: the #508 concern below doesn't apply. A parameter receiving Python scalars
				// that TensorFlow converts to one dtype, as the engine reads it in every node, is specified as a scalar of that dtype. What
				// a parameter receives as a Python scalar is computed only for such a function.
				ScalarDType scalar = this.scalarDTypes.get(param);

				if (scalar != null) {
					if (scalar.kind() == Kind.SCALAR) {
						DType dtype = scalar.dtypes().iterator().next();
						this.addInfo(INPUT_SIGNATURE_INFERENCE,
								"Parameter `" + param.getName() + "` of `" + this + "` receives Python scalars that TensorFlow converts to "
										+ dtype + ", and the function is exported as a SavedModel signature, so it is specified as a "
										+ "scalar of that dtype.");
						// The rank is the engine's too: `SCALAR` means the value converts to a rank-0 tensor of its dtype
						// (wala/ML#1459).
						specByParameter.put(param, new InputSignature.Single(new TensorType(dtype, List.of())));
						continue;
					}

					AbsenceReason reason = scalarAbsenceReason(scalar.kind());
					this.addInfo(INPUT_SIGNATURE_INFERENCE, "Parameter `" + param.getName() + "` of `" + this
							+ "` is not classified as tensor-typed, and no scalar specification is derived for it although the function "
							+ "is exported as a SavedModel signature: it " + scalarAbsenceDetail(scalar) + ".");
					addBlockingReason(blocking, param, reason);
					// Not reached: the specification above was the only one a non-tensor parameter may have.
					continue;
				}

				// Required and non-tensor. The developer's source code is correct as-is; this is a design opportunity, not a
				// problem. Emit a source-side recovery suggestion. The tool does not synthesize a TensorType here because wrapping
				// a Python primitive as a tensor changes AutoGraph's rewrite of Python control flow over the parameter (`range(n)`
				// becomes problematic, `if n > 0` becomes `tf.cond`, etc.). See #508 for the design decision. Continue the loop so
				// all blocking parameters surface their INFOs in one pass instead of one per refactoring rerun.
				this.addInfo(INPUT_SIGNATURE_INFERENCE,
						"Parameter `" + param.getName() + "` of `" + this + "` is not classified as tensor-typed and prevents "
								+ "input-signature inference. Consider changing `" + param.getName() + "` to accept a `tf.Tensor` "
								+ "(annotate as `" + param.getName() + ": tf.Tensor` and pass `tf.constant(...)` at call sites). "
								+ "If the change is appropriate for this function's semantics, rerunning the refactoring will infer "
								+ "a complete input signature including `" + param.getName() + "`.");
				addBlockingReason(blocking, param, AbsenceReason.NON_TENSOR_PARAMETER);
				// Not reached: every later check reads tensor evidence, which a non-tensor parameter does not have.
				continue;
			}

			// The reduction reads the conforming evidence, not everything observed: a call the callee is specified to reject is not
			// evidence of what it accepts (#888). Classification above deliberately still reads every node.
			Set<TensorType> contexts = param.getConformingTensorTypes();

			// Everything observed for this parameter came from a declared expected failure, so nothing of its own is left to reduce. What
			// the conforming callers pass may still be a container, whose element structure classification surfaced for exactly this case,
			// so the container branch below runs first and only its failure reports the exclusion (#888).
			// A parameter classified as a tensor from its type hint alone, in a function with no call-graph node, has no tensor types at
			// all, so it has no evidence to exclude and falls through to the no-evidence disposition below (#984). A container that only
			// expected-failure calls pass is such evidence too, though it carries no tensor types of its own (#978).
			boolean expectedFailureEvidenceOnly = contexts.isEmpty()
					&& ((param.getTensorTypes() != null && !param.getTensorTypes().isEmpty())
							|| TRUE.equals(param.isTensorContainer()) && FALSE.equals(param.isConformingTensorContainer()));

			// A container's element evidence outranks the parameter's own typing, and does so however much of the latter there is. A tuple
			// of tensors reaching a parameter is reported as the union of its elements' types, so the flat typing here is those very
			// elements flattened: reducing it writes one specification whose disagreeing members collapse to a wildcard, and binding a
			// pair to that specification makes the body's unpacking raise. The elements are what the callers actually pass, position by
			// position, so the nested structure is both the more precise answer and the only executable one (#888).
			// A container a TensorFlow library summary allocated, whose element structure the analysis does not read, such as the list
			// `tf.unstack` or `tf.split` returns: the summary stands one element in for every piece, and the tensor analysis types the
			// list itself as that element, so the flat typing describes one piece, not the value the function receives, and a
			// specification of it makes the body's unpacking raise. The parameter blocks, and the function is hybridized with a bare
			// decorator (#1012). A summary whose element structure is read, such as a Keras directory iterator's batch tuple, is an
			// ordinary modeled container and reduces as one.
			if (param.receivesLibraryContainer() && param.getContainerElementTypes() == null) {
				this.addInfo(INPUT_SIGNATURE_INFERENCE, "Parameter `" + param.getName() + "` of `" + this
						+ "` receives a list a TensorFlow operation returns, such as "
						+ "`tf.unstack` or `tf.split`, whose length and elements the analysis does not model; the signature is dropped.");
				addBlockingReason(blocking, param, AbsenceReason.TENSOR_CONTAINER_UNSUPPORTED);
				// Not reached: the container reduction needs an element structure this container lacks, and the flat typing the dtype
				// reduction would read describes one piece rather than the value received.
				continue;
			}

			if (param.isTensorContainer() != null && param.isTensorContainer() && param.getContainerElementTypes() != null
					&& !contexts.isEmpty()) {
				this.reduceContainerElements(param, specByParameter, blocking);
				// The flat reduction is not reached: the flat typing is the elements flattened, which the element reduction outranks. Every
				// position is reduced there, and each one that bottoms contributes all of its reasons.
				continue;
			}

			// A container whose element structure is not modeled blocks even when flat evidence is present. That flat evidence is at best
			// the elements' types mixed with non-container arguments from other call sites, so no single specification admits the sequence,
			// and binding the sequence to one raises on the first call (#976). Only the modeled form above has a reduction. The container
			// must reach from a conforming call site: one passed only by a call the tests declare must fail is evidence of what the
			// function rejects, and the flat reduction of the conforming evidence stands (#892).
			boolean unmodeledContainer = TRUE.equals(param.isConformingTensorContainer()) && param.getContainerElementTypes() == null;

			if (contexts.isEmpty() || unmodeledContainer) {
				/*
				 * Category (b): tensor-classified without conforming Phase 2 (Ariadne call-site) shape/dtype evidence, or classified as a
				 * container whose element structure is not modeled whatever flat evidence it carries (#976). The ways to land here have
				 * different evidence situations, so each names its own disposition rather than sharing one tracker (#782). Phase 3
				 * (container) leaves `isTensorContainer()` TRUE, and so does a Phase 2 hit that also asked the container question, which is
				 * how an unmodeled container with flat evidence arrives here; Phase 1 (type hint) returns before the container question is
				 * asked, leaving it null. FALSE reaches here only on the expected-failure route (#888), where a Phase 2 hit whose every
				 * type was excluded asked the container question and got no for an answer; on the Phase 3 route a FALSE verdict falls
				 * through to `tensor = FALSE`, i.e. category (a).
				 */
				AbsenceReason reason;

				// The container arm is chosen by a conforming call's container, as `unmodeledContainer` above is. A container that only a
				// call the tests declare must fail passes is evidence of what the function rejects, so it names no form here, and such a
				// parameter falls through to the expected-failure arm (#978).
				if (TRUE.equals(param.isConformingTensorContainer())) {
					// The sequence reduction (#781): a list or tuple of tensors with a modeled element structure reduces each element
					// position independently through `inferSpec`, and the parameter contributes a nested entry rather than blocking.
					if (param.getContainerElementTypes() != null) {
						this.reduceContainerElements(param, specByParameter, blocking);
						// Not reached, as for the container route above.
						continue;
					}

					// An arity disagreement and an unmodeled form are separate findings, and both are reported when both hold, in the
					// order the extraction found them. With neither found specifically, the form is still not one the reduction models.
					List<AbsenceReason> formReasons = param.getContainerFormReasons().isEmpty()
							? List.of(AbsenceReason.TENSOR_CONTAINER_UNSUPPORTED)
							: param.getContainerFormReasons();

					for (AbsenceReason formReason : formReasons) {
						if (formReason == AbsenceReason.HETEROGENEOUS_ARITY)
							// TensorFlow rejects a sequence of a different length than the signature declares, and no wildcard length
							// exists, so no single signature admits call sites passing lists of disagreeing lengths.
							this.addInfo(INPUT_SIGNATURE_INFERENCE,
									"Parameter `" + param.getName() + "` of `" + this
											+ "` receives lists of tensors whose lengths disagree "
											+ "across call sites; an input signature fixes the length, so no single signature admits them "
											+ "all and input-signature inference is dropped.");
						else
							// A container form the reduction does not model: a dict or set, an element structure the analysis cannot
							// enumerate, a nested container, a position without tensor evidence, or container and non-container values
							// mixed at the call sites. The wizard text deliberately cites no tracker (#782).
							this.addInfo(INPUT_SIGNATURE_INFERENCE,
									"Parameter `" + param.getName() + "` of `" + this + "` is classified as a container of tensors of a "
											+ "form not currently reduced to an input signature; the signature is dropped.");

						addBlockingReason(blocking, param, formReason);
					}

					// Not reached: the dtype reduction below has only the unmodeled container's elements flattened to read, which no
					// single spec admits.
					continue;
				} else if (expectedFailureEvidenceOnly) {
					// Tensor-typed, or passed a container of tensors, but only by calls the tests declare must fail, and the conforming
					// callers passed no container either. Nothing a specification may be derived from is left, so the function is
					// hybridized with a bare decorator.
					this.addInfo(INPUT_SIGNATURE_INFERENCE,
							"Every tensor or container of tensors observed for parameter `" + param.getName() + "` of `" + this
									+ "` comes from a call site "
									+ "the tests declare must fail, so it describes an input the function rejects rather than one it "
									+ "accepts, and the conforming call sites carry no container evidence in its place; input-signature "
									+ "inference is dropped and the function is hybridized with a bare decorator.");
					reason = AbsenceReason.EXPECTED_FAILURE_EVIDENCE_ONLY;
				} else {
					// A bare `x: tf.Tensor` annotation carries no dtype, and `tf.function(input_signature=...)` admits no dtype-⊤ (#494),
					// so there is no valid `TensorSpec` to synthesize from this signal and no follow-up to point at.
					this.addInfo(INPUT_SIGNATURE_INFERENCE,
							"Parameter `" + param.getName() + "` of `" + this + "` is classified as tensor-typed via its type hint, but a "
									+ "type hint carries no dtype and an input signature requires a concrete one; input-signature "
									+ "inference is dropped. Passing `tf.constant(...)` at the call sites would supply the missing "
									+ "shape and dtype evidence.");
					reason = AbsenceReason.TYPE_HINT_WITHOUT_DTYPE;
				}

				addBlockingReason(blocking, param, reason);
				// One reason: the two dispositions left are the two answers to whether every tensor type observed came from a declared
				// failure, so exactly one holds. The dtype reduction below is not reached, since there is either no conforming evidence to
				// reduce or only an unmodeled container's elements flattened, which no single spec admits.
				continue;
			}

			DType pin = this.eagerEffectiveDtypePins.get(param);

			if (pin != null) {
				// The repair direction of issue 861, Case 1: the parameter's direct consumers all impose one concrete dtype that
				// diverges from the argument evidence, so the spec pins the eager-effective dtype. The boundary cast then reproduces
				// exactly what eager execution did at each op (runtime-verified on the pinned TF 2.9.3), where emitting the observed
				// dtype would carry the mismatch into the trace.
				Optional<TensorType> observed = inferSpec(contexts);

				if (observed.isPresent()) {
					TensorType pinned = new TensorType(pin, observed.get().getDims());
					this.addInfo(INPUT_SIGNATURE_INFERENCE,
							"Parameter `" + param.getName() + "` of `" + this + "` receives arguments observed as "
									+ observed.get().getDType() + " but combines them with " + pin + " tensors; eager execution coerces "
									+ "at each operation, so the spec pins the eager-effective dtype " + pin + ".");

					specByParameter.put(param, new InputSignature.Single(observed.get().isSparse() ? pinned.asSparse() : pinned));

					continue;
				}
			}

			Optional<TensorType> spec = inferSpec(contexts);
			if (spec.isEmpty()) {
				/*
				 * `inferSpec` reduced to bottom. With the per-context reduction
				 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/480) it drops for three reasons: heterogeneous
				 * dtype (|D| ≠ 1), dtype-⊤ (a single agreed `UNKNOWN`), or mixed sparse/dense
				 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/642), plus a `None` member, which a call passing
				 * `None` contributes (wala/ML#1040). Shape-⊤ and symbolic-dim no longer drop here—it emits a coarse `TensorType(dtype,
				 * null)` or a `SymbolicDim` wildcard instead. Classify in `inferSpec`'s own precedence order (dtype before sparseness) so
				 * the first reason is exact, and emit a per-parameter INFO naming each reason that holds; see
				 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/510.
				 */
				String prefix = "Parameter `" + param.getName() + "` of `" + this + "` ";

				for (AbsenceReason reason : classifyDtypeBottoms(contexts)) {
					this.addInfo(INPUT_SIGNATURE_INFERENCE, prefix + dropMessage(reason));
					addBlockingReason(blocking, param, reason);
				}

				continue;
			}

			specByParameter.put(param, new InputSignature.Single(spec.get()));
		}

		// A declared failure was set aside as evidence (#888), but it still runs against the signature, which validates the argument before
		// the body does. Where the signature would reject that argument with an exception the declaring guard does not admit, emitting it
		// would make the test fail, so the signature is withheld (#1005).
		for (Map.Entry<Parameter, InputSignature.SpecEntry> entry : specByParameter.entrySet()) {
			Optional<String> rejection = this.guardedCallRejection(entry.getKey(), entry.getValue());

			if (rejection.isPresent()) {
				this.addInfo(INPUT_SIGNATURE_INFERENCE,
						"Parameter `" + entry.getKey().getName() + "` of `" + this + "` would be specified by a signature that rejects the "
								+ "argument a call declared to fail passes it, raising " + rejection.get() + " before the body runs, "
								+ "which the call's guard does not admit; emitting the signature would make that test fail, so "
								+ "input-signature inference is dropped and the function is hybridized with a bare decorator.");
				addBlockingReason(blocking, entry.getKey(), AbsenceReason.WITHHELD_DECLARED_FAILURE_EXCEPTION);
			}
		}

		// An unknown-rank spec where every context that resolved agrees on one rank: the unknown comes from a context the analysis did not
		// resolve, not from the callers, and it discards a rank the body or a traced caller may need, so the signature is withheld (#1150).
		for (Map.Entry<Parameter, InputSignature.SpecEntry> entry : specByParameter.entrySet())
			if (entry.getValue() instanceof InputSignature.Single single && single.type().getDims() == null
					&& isPartialRank(entry.getKey().getConformingTensorTypes())) {
				this.addInfo(INPUT_SIGNATURE_INFERENCE,
						"Parameter `" + entry.getKey().getName() + "` of `" + this
								+ "` receives tensors of one rank at some call sites and "
								+ "a tensor whose shape could not be determined at others, so its specification would have an unknown "
								+ "rank, which an operation needing the rank rejects at trace time; input-signature inference is dropped "
								+ "and the function is hybridized with a bare decorator.");
				addBlockingReason(blocking, entry.getKey(), AbsenceReason.WITHHELD_PARTIAL_RANK);
			}

		/*
		 * Suffix rule. `input_signature` covers a prefix of the parameter list positionally, so an omittable parameter can only actually be
		 * omitted when nothing after it contributes a spec: dropping one that precedes a spec would bind that spec to the dropped
		 * parameter's position. Python's grammar already forces defaults to trail the non-defaulted parameters, but it permits a defaulted
		 * tensor parameter after a defaulted non-tensor one, which is the `def call(self, x, training=False, mask=None)` shape (#787).
		 */
		int lastSpecPosition = -1;
		for (int i = 0; i < nonSelfParameters.size(); i++)
			if (specByParameter.containsKey(nonSelfParameters.get(i)))
				lastSpecPosition = i;

		for (int i = 0; i < lastSpecPosition; i++) {
			Parameter param = nonSelfParameters.get(i);

			if (omittable.remove(param)) {
				deletedDefaults.remove(param);
				this.addInfo(INPUT_SIGNATURE_INFERENCE,
						"Parameter `" + param.getName() + "` of `" + this + "` has a default value and "
								+ (param.getSuppliedDefaultDeletion() != null && param.getSuppliedDefaultDeletion().applies()
										? "every caller passing it passes the default"
										: "no caller passes it")
								+ ", but a later "
								+ "parameter needs a spec, and an input signature covers parameters by position; leaving it out would "
								+ "apply the later parameter's spec to it. Input-signature inference is dropped.");
				addBlockingReason(blocking, param, AbsenceReason.DEFAULTED_PARAMETER_PRECEDES_SPEC);
			}
		}

		// Report per-parameter reasons in declaration order. The suffix rule can block a parameter that precedes one already blocked in
		// the first pass, so insertion order is not declaration order.
		Map<Parameter, Set<AbsenceReason>> orderedBlocking = new LinkedHashMap<>();
		for (Parameter param : nonSelfParameters)
			if (blocking.containsKey(param))
				orderedBlocking.put(param, Collections.unmodifiableSet(blocking.get(param)));

		this.blockingParameterReasons = orderedBlocking;

		// A signature must be total over the parameters: any blocking reason makes the whole result Absent, even if some parameters
		// reduced. The reason carried is the first parameter's first, in declaration order.
		if (!orderedBlocking.isEmpty())
			return new InferenceResult.Absent(orderedBlocking.values().iterator().next().iterator().next());

		// Degenerate case: nothing blocked, yet no parameter contributed a spec, so there is nothing to describe. Either the function has
		// no non-`self` parameter at all, or every one of them was omittable, which means none is a tensor. Both are unreachable from the
		// refactoring, whose call sites are gated on `getHasTensorParameter()`; reaching here signals a direct, unguarded call.
		if (specByParameter.isEmpty())
			throw new IllegalStateException("Cannot infer an input signature for `" + this + "`: no non-self parameter contributes a spec ("
					+ nonSelfParameters.size() + " non-self parameter(s), " + omittable.size()
					+ " omittable). Refactoring call sites are gated on `getHasTensorParameter()`.");

		// Retain the per-parameter mapping for consumers needing parameter-level attribution of the reduced spec (the unresolved
		// statically-read-axis precondition resolves its parameter ordinals through it; issue 811).
		this.inferredSpecByParameter = Collections.unmodifiableMap(specByParameter);

		// The deletions the omitted parameters need, applied only together with the signature that needs them.
		List<SuppliedDefaultDeletion.Deletion> deletions = new ArrayList<>();
		for (Parameter param : deletedDefaults)
			deletions.addAll(param.getSuppliedDefaultDeletion().deletions());
		this.suppliedDefaultDeletions = List.copyOf(deletions);
		this.deletedDefaultParameters = List.copyOf(deletedDefaults);

		return new InferenceResult.Inferred(new InputSignature(new ArrayList<>(specByParameter.values())));
	}

	/**
	 * The reason a parameter of a function exported as a SavedModel signature gets no scalar specification (issue 1352), by what it
	 * receives as a Python scalar: Python scalars converting to several dtypes conflict, as tensors of several dtypes do; an {@code int} of
	 * unknown value converts to a dtype the analysis can't determine, {@code int32} or {@code int64}; and a value that isn't a Python
	 * scalar, or that the analysis can't tell is one, has no specification, as for any non-tensor parameter.
	 *
	 * @param kind What the parameter receives, other than {@link Kind#SCALAR}.
	 * @return The reason.
	 */
	private static AbsenceReason scalarAbsenceReason(Kind kind) {
		return switch (kind) {
		case MIXED -> AbsenceReason.HETEROGENEOUS_DTYPE;
		case INT_OF_UNKNOWN_VALUE -> AbsenceReason.UNKNOWN_DTYPE;
		case NOT_SCALAR, UNKNOWN -> AbsenceReason.NON_TENSOR_PARAMETER;
		case SCALAR -> throw new IllegalArgumentException("A Python scalar of one dtype has a specification.");
		};
	}

	/**
	 * Says why a parameter receiving the given value gets no scalar specification (issue 1352), for its INFO.
	 *
	 * @param scalar What the parameter receives, other than {@link Kind#SCALAR}.
	 * @return The clause, beginning with a verb.
	 */
	private static String scalarAbsenceDetail(ScalarDType scalar) {
		return switch (scalar.kind()) {
		case MIXED -> "receives Python scalars that TensorFlow converts to different dtypes, " + new TreeSet<>(scalar.dtypes())
				+ ", which no one specification admits";
		case INT_OF_UNKNOWN_VALUE -> "receives a Python int whose value is unknown, which TensorFlow converts to int32 or to int64 by its "
				+ "value";
		case NOT_SCALAR -> "receives a value that is not a Python int, float or bool, such as a string or an object";
		case UNKNOWN -> "receives a value the analysis can't tell is a Python scalar";
		case SCALAR -> throw new IllegalArgumentException("A Python scalar of one dtype has a specification.");
		};
	}

	/**
	 * The exception TensorFlow raises when an input signature rejects an argument, by the specification's form and the argument's kind, as
	 * measured on TensorFlow 2.9.3 (#1005).
	 */
	private enum SignatureRejection {
		/** The argument conforms to the specification, so the signature does not intervene and the body raises as before. */
		CONFORMS(null),

		/**
		 * A flat dense specification rejects a non-container argument that does not conform (a tensor of another shape or dtype,
		 * {@code None}, a string, an object), and a nested one rejects a list or tuple of another structure, raising {@code ValueError}. A
		 * Python number is not on this list, since it converts to a scalar specification.
		 */
		VALUE_ERROR("ValueError"),

		/** A nested specification rejects a non-container argument, raising {@code TypeError}. */
		TYPE_ERROR("TypeError"),

		/**
		 * The exception depends on more than the specification's form and the argument's kind, so it is not predicted. A flat specification
		 * converts a container argument, which may conform or may raise {@code ValueError} or {@code InvalidArgumentError} depending on its
		 * elements. A nested one indexes a dict or set, raising {@code KeyError} or {@code TypeError}. A sparse or ragged specification
		 * raises {@code TypeError} for {@code None} or a dense tensor but {@code ValueError} for a wrong dtype.
		 */
		UNPREDICTED(null);

		/** The simple name of the exception raised, or {@code null} when none is raised or it is not predicted. */
		private final String exception;

		SignatureRejection(String exception) {
			this.exception = exception;
		}

		/** True iff {@code guard} admits what this rejection raises. */
		boolean admittedBy(ExpectedFailureContextAnalysis.Guard guard) {
			return this.exception == null ? guard.admitsAny() : guard.admits(this.exception);
		}

		@Override
		public String toString() {
			return this.exception == null ? "an exception that depends on the argument's elements" : "`" + this.exception + "`";
		}
	}

	/**
	 * Whether {@code entry}, the specification inferred for {@code param}, rejects the argument some declared failure passes it with an
	 * exception that failure's guard does not admit, so emitting it would make the test fail (#1005). A guard naming a {@code tf.errors}
	 * class is judged like any other: a data-dependent op error, such as an out-of-range {@code tf.gather}, survives a bare decorator, and
	 * only the signature's earlier rejection changes it.
	 *
	 * @param param A parameter that reduced to a specification.
	 * @param entry The specification it reduced to.
	 * @return The exception that would escape, rendered for the status message, or empty when no declared failure is affected.
	 */
	private Optional<String> guardedCallRejection(Parameter param, InputSignature.SpecEntry entry) {
		// Every rejected call is collected, so the message does not depend on the order the nodes are visited in (#1321).
		Set<SignatureRejection> rejections = EnumSet.noneOf(SignatureRejection.class);

		for (Map.Entry<CGNode, List<List<ExpectedFailureContextAnalysis.Guard>>> node : this.callGuards.entrySet()) {
			// A node whose evidence was kept is one the specification was derived from, so it is not judged as a rejected call.
			if (!this.expectedFailureNodes.contains(node.getKey()))
				continue;

			SignatureRejection rejection = this.signatureRejection(param, entry, node.getKey());

			if (rejection == SignatureRejection.CONFORMS)
				continue;

			for (List<ExpectedFailureContextAnalysis.Guard> guards : node.getValue()) {
				// Only a declared failure is judged; an `except` clause around it declares nothing (#1014).
				if (guards.stream().filter(guard -> !guard.handler()).anyMatch(rejection::admittedBy))
					continue;

				rejections.add(rejection);
			}
		}

		return rejections.isEmpty() ? Optional.empty()
				: Optional.of(rejections.stream().map(SignatureRejection::toString).collect(Collectors.joining(" or ")));
	}

	/**
	 * What {@code entry} does with the argument the declared failure reaching {@code node} passes {@code param}.
	 *
	 * @param param The parameter.
	 * @param entry The specification inferred for it.
	 * @param node An expected-failure node of this {@link Function}.
	 * @return Whether the argument conforms, or the exception the rejection raises.
	 */
	private SignatureRejection signatureRejection(Parameter param, InputSignature.SpecEntry entry, CGNode node) {
		GuardedArgument kind = this.guardedArgumentKinds.getOrDefault(node, Map.of()).getOrDefault(param.getIndex(), GuardedArgument.OTHER);

		if (entry instanceof InputSignature.Sequence)
			return switch (kind) {
			case SEQUENCE -> SignatureRejection.VALUE_ERROR;
			case NON_SEQUENCE_CONTAINER -> SignatureRejection.UNPREDICTED;
			case TENSORS, OTHER -> SignatureRejection.TYPE_ERROR;
			};

		if (kind == GuardedArgument.SEQUENCE || kind == GuardedArgument.NON_SEQUENCE_CONTAINER)
			return SignatureRejection.UNPREDICTED;

		TensorType spec = ((InputSignature.Single) entry).type();
		Set<TensorType> passed = param.getTensorTypes(node);

		// Only an argument that holds nothing but tensors may conform; one that may also be `None` is rejected whenever it is.
		if (kind == GuardedArgument.TENSORS && !passed.isEmpty() && passed.stream().allMatch(t -> conforms(t, spec)))
			return SignatureRejection.CONFORMS;

		boolean ragged = spec.getDims() != null && spec.getDims().stream().anyMatch(RaggedDim.class::isInstance);

		return spec.isSparse() || ragged ? SignatureRejection.UNPREDICTED : SignatureRejection.VALUE_ERROR;
	}

	/**
	 * True iff a tensor of type {@code type} is known to satisfy the specification {@code spec}: the same concrete dtype and sparseness,
	 * and a shape matching it axis by axis, a fixed axis of the specification requiring the same fixed extent.
	 *
	 * @param type The type of an argument.
	 * @param spec The specification.
	 * @return Whether the argument conforms; false when that is not known.
	 */
	private static boolean conforms(TensorType type, TensorType spec) {
		if (type.getDType() == DType.UNKNOWN || type.getDType() != spec.getDType() || type.isSparse() != spec.isSparse())
			return false;

		List<Dimension<?>> wanted = spec.getDims();

		if (wanted == null)
			return true;

		List<Dimension<?>> actual = type.getDims();

		if (actual == null || actual.size() != wanted.size())
			return false;

		for (int i = 0; i < wanted.size(); i++)
			if (wanted.get(i) instanceof NumericDim && !wanted.get(i).equals(actual.get(i)))
				return false;

		return true;
	}

	/** The exception tracing raises for an operation whose static shape check fails, as measured on TensorFlow 2.9.3 (#1014). */
	private static final String TRACE_TIME_SHAPE_EXCEPTION = "ValueError";

	/** The exception tracing raises for an operation whose operands' dtypes disagree, as measured on TensorFlow 2.9.3 (#1014). */
	private static final String TRACE_TIME_DTYPE_EXCEPTION = "TypeError";

	/**
	 * Whether a bare {@code tf.function} may change how a guard around a call to this function dispatches on the exception the call raises,
	 * so that converting it would change the program's behavior (#1014). A kernel raises a {@code tf.errors} class as it runs, but a bare
	 * decorator traces the function with the argument's own shape and dtype, and where a static check fails on them, tracing raises in
	 * place of the kernel: {@code ValueError} for a shape and {@code TypeError} for a dtype. A data-dependent error, such as an
	 * out-of-range {@code tf.gather} or a failed {@code tf.debugging.assert_positive}, is still raised by the kernel. The two cannot be
	 * told apart from the body, but a call outside every guard that passes the same type traced without a static error, so such an argument
	 * is no hazard. Any other argument is: one of another shape or dtype, one whose type is not fully known, and a container, a
	 * {@code None}, or anything else that is not only tensors.
	 * <p>
	 * A guard distinguishes the two exceptions where it treats them differently. An expected-failure guard declares that the call raises
	 * what it admits, so it distinguishes only when it may admit a {@code tf.errors} class and does not admit what tracing raises: one
	 * admitting no {@code tf.errors} class declares an exception that is not a kernel's, which tracing raises where the body does. A
	 * {@code try} statement declares nothing about whether the call raises, so its {@code except} clauses distinguish when the first to
	 * catch what tracing raises is not the first to catch a kernel's error, in either direction: {@code except InvalidArgumentError}
	 * catches the eager error and lets the traced one escape, and {@code except ValueError} the reverse.
	 *
	 * @return The exceptions tracing may raise that some guard treats differently, rendered for the status message, or empty when no
	 *         guarded call is affected.
	 */
	private Optional<String> tracingChangesGuardedException() {
		// Every guarded call's exceptions are collected, so the message does not depend on the order the nodes are visited in (#1321).
		Set<String> distinguished = new TreeSet<>();

		for (Map.Entry<CGNode, List<List<ExpectedFailureContextAnalysis.Guard>>> node : this.callGuards.entrySet()) {
			Set<String> raised = this.traceTimeExceptions(node.getKey());

			if (raised.isEmpty())
				continue;

			for (List<ExpectedFailureContextAnalysis.Guard> guards : node.getValue()) {
				List<ExpectedFailureContextAnalysis.Guard> declared = guards.stream().filter(guard -> !guard.handler()).toList();
				List<ExpectedFailureContextAnalysis.Guard> handlers = guards.stream().filter(ExpectedFailureContextAnalysis.Guard::handler)
						.toList();

				raised.stream().filter(exception -> declaredDistinguishes(declared, exception) || handlersDistinguish(handlers, exception))
						.forEach(distinguished::add);
			}
		}

		return distinguished.isEmpty() ? Optional.empty()
				: Optional.of(distinguished.stream().map(e -> "`" + e + "`").collect(Collectors.joining(" or ")));
	}

	/**
	 * True iff the expected-failure guards {@code declared} around a call may admit the error a failed static check is raised as eagerly
	 * but not {@code exception}, which tracing may raise in its place (#1014).
	 *
	 * @param declared The expected-failure guards around the call.
	 * @param exception The simple name of an exception tracing may raise.
	 * @return Whether the guards distinguish the two.
	 */
	private static boolean declaredDistinguishes(List<ExpectedFailureContextAnalysis.Guard> declared, String exception) {
		return declared.stream().anyMatch(ExpectedFailureContextAnalysis.Guard::mayAdmitStaticOpError)
				&& declared.stream().noneMatch(guard -> guard.admits(exception));
	}

	/**
	 * True iff the first of the {@code except} clauses {@code handlers} to catch {@code exception}, which tracing may raise, is not the
	 * first to catch the error a failed static check is raised as eagerly (#1014). A clause catching what is unknown may be either. A
	 * clause naming only another {@code tf.errors} class, as {@code except tf.errors.OutOfRangeError} around a loop does, catches neither.
	 *
	 * @param handlers The {@code except} clauses around the call, in the order Python tries them.
	 * @param exception The simple name of an exception tracing may raise.
	 * @return Whether the clauses distinguish the two.
	 */
	private static boolean handlersDistinguish(List<ExpectedFailureContextAnalysis.Guard> handlers, String exception) {
		for (ExpectedFailureContextAnalysis.Guard handler : handlers) {
			if (!handler.resolved())
				return true;

			boolean traced = handler.admits(exception);

			if (traced != handler.admitsStaticOpError())
				return true;

			if (traced)
				return false;
		}

		return false;
	}

	/**
	 * What a {@code try} statement in {@code nodes}' own code dispatches on, around a call that may run a TensorFlow operation, that
	 * converting the function changes (#1014). Converting the function makes that code a trace, so the operation no longer runs inside the
	 * {@code try}: an error its kernel raises is raised when the graph runs, outside the statement, so any clause that may catch a kernel's
	 * error is bypassed, whatever else it catches. A failed static check is raised at trace time instead, as {@code ValueError} or
	 * {@code TypeError}, so a clause catching one of those but no kernel's error now catches what it let escape. What the call is passed
	 * cannot be told from any call outside the {@code try}, so the clauses alone decide.
	 *
	 * @param nodes The call-graph nodes of this {@link Function}.
	 * @param analysis The guard analysis, for the {@code except} clauses around each call.
	 * @param callGraph The call graph, for each call's targets.
	 * @return What the clauses dispatch on, rendered for the status message, or empty when there is no such call.
	 */
	private static Optional<String> bodyHandlerChange(Set<CGNode> nodes, ExpectedFailureContextAnalysis analysis, CallGraph callGraph) {
		for (CGNode node : nodes) {
			IR ir = node.getIR();

			if (ir == null)
				continue;

			for (SSAInstruction instruction : Iterator2Iterable.make(ir.iterateNormalInstructions())) {
				if (!(instruction instanceof SSAAbstractInvokeInstruction invoke))
					continue;

				List<ExpectedFailureContextAnalysis.Guard> handlers = analysis.handlersAround(node, invoke);

				if (handlers.isEmpty())
					continue;

				if (!mayRunTensorFlow(callGraph, node, invoke.getCallSite()))
					continue;

				// A clause that cannot be read is caught below, since it distinguishes what tracing raises as well.
				if (handlers.stream().anyMatch(ExpectedFailureContextAnalysis.Guard::admitsOpError))
					return Optional.of("a TensorFlow error, which a traced function raises when its graph runs, outside the try statement");

				Set<String> distinguished = Set.of(TRACE_TIME_SHAPE_EXCEPTION, TRACE_TIME_DTYPE_EXCEPTION).stream()
						.filter(exception -> handlersDistinguish(handlers, exception)).collect(Collectors.toCollection(TreeSet::new));

				if (!distinguished.isEmpty())
					return Optional.of(distinguished.stream().map(e -> "`" + e + "`").collect(Collectors.joining(" or "))
							+ ", which tracing raises in place of a TensorFlow error");
			}
		}

		return Optional.empty();
	}

	/**
	 * True iff the call at {@code site} in {@code node} may run a TensorFlow operation, and so raise a kernel's error: some target is
	 * TensorFlow's or the program's own code, directly or through a synthesized trampoline (#1014). A builtin or another library cannot.
	 *
	 * @param callGraph The call graph.
	 * @param node The node making the call.
	 * @param site The call.
	 * @return Whether the call may run a TensorFlow operation.
	 */
	private static boolean mayRunTensorFlow(CallGraph callGraph, CGNode node, CallSiteReference site) {
		for (CGNode target : callGraph.getPossibleTargets(node, site)) {
			if (runsTensorFlow(target))
				return true;

			if (!(target.getMethod() instanceof AstMethod))
				for (CGNode forwarded : Iterator2Iterable.make(callGraph.getSuccNodes(target)))
					if (runsTensorFlow(forwarded))
						return true;
		}

		return false;
	}

	/**
	 * True iff {@code node} is the program's own code or a TensorFlow API.
	 *
	 * @param node A call-graph node.
	 * @return Whether the node may run a TensorFlow operation itself.
	 */
	private static boolean runsTensorFlow(CGNode node) {
		String name = node.getMethod().getDeclaringClass().getName().toString();
		return node.getMethod() instanceof AstMethod || name.startsWith(TENSORFLOW_TYPE_NAME_PREFIX)
				|| name.startsWith(SYNTHETIC_TENSORFLOW_TYPE_NAME_PREFIX);
	}

	/** The type-name prefix of a TensorFlow API that the front end synthesizes, as in {@code L$tensorflow/keras/layers/}. */
	private static final String SYNTHETIC_TENSORFLOW_TYPE_NAME_PREFIX = "L$tensorflow/";

	/**
	 * The exceptions tracing may raise, in place of the body's, for what the guarded call reaching {@code node} passes this function's
	 * tensor parameters, judged against what every call-graph node not reached only from guarded calls passes them (#1014).
	 *
	 * @param node A node of this {@link Function} reached only from guarded call sites.
	 * @return The simple names of the exceptions; empty when every argument has a type some other call passes.
	 */
	private Set<String> traceTimeExceptions(CGNode node) {
		Set<String> ret = new HashSet<>();
		Map<Integer, GuardedArgument> kinds = this.guardedArgumentKinds.getOrDefault(node, Map.of());

		for (Parameter param : this.getParameters()) {
			if (param.isSelf() || !TRUE.equals(param.isTensor()))
				continue;

			Set<TensorType> passed = param.getTensorTypes(node);

			if (kinds.getOrDefault(param.getIndex(), GuardedArgument.OTHER) != GuardedArgument.TENSORS || passed.isEmpty()) {
				ret.add(TRACE_TIME_SHAPE_EXCEPTION);
				ret.add(TRACE_TIME_DTYPE_EXCEPTION);
				continue;
			}

			Set<TensorType> others = param.getTensorTypesOutside(this.callGuards.keySet()).stream().filter(Function::isFullyKnown)
					.collect(Collectors.toSet());

			for (TensorType type : passed)
				ret.addAll(traceTimeExceptions(type, others));
		}

		return ret;
	}

	/**
	 * The exceptions tracing may raise for an argument of type {@code type}, given the fully known types {@code others} that the calls
	 * outside every guard pass the same parameter (#1014). A type among them traced without a static error. Otherwise a shape no other call
	 * passes, beside a dtype one does, may fail a static shape check; a dtype no other call passes, beside a shape one does, may fail a
	 * static dtype check; and anything else may fail either. Since {@code others} are fully known, a shape or dtype of {@code type} that is
	 * not is passed by no other call.
	 *
	 * @param type The type of the guarded call's argument.
	 * @param others The fully known types the unguarded calls pass.
	 * @return The simple names of the exceptions; empty when {@code type} is among {@code others}.
	 */
	private static Set<String> traceTimeExceptions(TensorType type, Set<TensorType> others) {
		if (others.contains(type))
			return Set.of();

		boolean dtypeSeen = others.stream().anyMatch(other -> other.getDType() == type.getDType());
		boolean shapeSeen = others.stream().anyMatch(other -> other.getDims().equals(type.getDims()));

		if (dtypeSeen && !shapeSeen)
			return Set.of(TRACE_TIME_SHAPE_EXCEPTION);

		if (shapeSeen && !dtypeSeen)
			return Set.of(TRACE_TIME_DTYPE_EXCEPTION);

		return Set.of(TRACE_TIME_SHAPE_EXCEPTION, TRACE_TIME_DTYPE_EXCEPTION);
	}

	/**
	 * True iff {@code type} has a concrete dtype and a shape every axis of which is a concrete extent, so that it determines the trace a
	 * bare decorator makes for it.
	 *
	 * @param type A tensor type.
	 * @return Whether the type is fully known.
	 */
	private static boolean isFullyKnown(TensorType type) {
		return type.getDType() != DType.UNKNOWN && type.getDims() != null && type.getDims().stream().allMatch(NumericDim.class::isInstance);
	}

	/**
	 * Classifies and reports one element position of a sequence-container parameter whose {@link #inferSpec} reduced to bottom, mirroring
	 * the flat parameter's drop classification (dtype disagreement, dtype-⊤, then mixed sparseness, in {@link #inferSpec}'s own precedence
	 * order) with the element position named in the diagnostic (#781).
	 *
	 * @param param The sequence-container parameter.
	 * @param element The zero-based element position that did not reduce.
	 * @param contexts The element position's {@link TensorType}s across call contexts.
	 * @return Every blocking {@link AbsenceReason} of the position, from {@link #classifyDtypeBottoms(Set)}, each reported in its own INFO.
	 */
	private Set<AbsenceReason> reportElementDrop(Parameter param, int element, Set<TensorType> contexts) {
		Set<AbsenceReason> reasons = classifyDtypeBottoms(contexts);
		String prefix = "Element " + element + " of parameter `" + param.getName() + "` of `" + this + "` ";

		for (AbsenceReason reason : reasons)
			this.addInfo(INPUT_SIGNATURE_INFERENCE, prefix + dropMessage(reason));

		return reasons;
	}

	/**
	 * The sentence naming why {@link #inferSpec} reduced to bottom, for one {@link AbsenceReason}. Appended to a prefix that identifies the
	 * parameter or the element position, so the flat and container paths share one wording per reason and cannot drift apart.
	 * <p>
	 * Kept as data keyed by the reason rather than as a branch beside each emission. The two emission sites previously each carried their
	 * own copy of the same four-way choice, which is the shape that let one defect live at both of them
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/969).
	 *
	 * @param reason A classified reason, from {@link #classifyDtypeBottoms(Set)}.
	 * @return The sentence for that reason, without the identifying prefix.
	 */
	public static String dropMessage(AbsenceReason reason) {
		return switch (reason) {
		case HETEROGENEOUS_DTYPE -> "receives tensors with conflicting dtypes across call sites, so a single input signature cannot be inferred; it is dropped.";
		case PARTIAL_DTYPE -> "receives tensors of one dtype at some call sites and a tensor whose dtype could not be determined at others, so a single input signature cannot be inferred; it is dropped. The call sites do not disagree; one could not be resolved.";
		case UNKNOWN_DTYPE -> "receives a tensor whose dtype cannot be determined, so a single input signature cannot be inferred; it is dropped.";
		case RECEIVES_NONE -> "receives None at some call sites and a tensor at others, and a tensor specification rejects None, so a single input signature cannot be inferred; it is dropped.";
		default -> "is sparse at some call sites and dense at others, so a single input signature cannot be inferred; it is dropped.";
		};
	}

	/**
	 * Classifies why {@link #inferSpec} reduced to bottom for one parameter or container element position: the first of
	 * {@link #classifyDtypeBottoms(Set)}, the reason reported when only one is.
	 *
	 * @param contexts The {@link TensorType}s observed for the parameter or element position across call contexts.
	 * @return The first reason {@link #classifyDtypeBottoms(Set)} reports.
	 */
	public static AbsenceReason classifyDtypeBottom(Set<TensorType> contexts) {
		return classifyDtypeBottoms(contexts).iterator().next();
	}

	/**
	 * Classifies every reason {@link #inferSpec} reduced to bottom for one parameter or container element position. The axes are
	 * independent of one another, so a parameter can bottom on several at once, such as a call passing {@code None} beside two that
	 * disagree about the dtype, and each is reported, as every failed precondition of a function is. The order is the precedence the
	 * reasons had when only one was reported, so the first is that reason: {@code None}, then the dtype axis, then the sparseness axis.
	 * <p>
	 * {@code None}'s dtype and layout are meaningless (wala/ML#1040), so a {@code None} member is left out of both of the other axes: read
	 * as {@code UNKNOWN} it would report an unresolved context, and read as dense it would report a mixed layout beside a sparse tensor.
	 * <p>
	 * {@code UNKNOWN} is excluded from the concrete dtype set before the set is sized. Counting it as a member made
	 * {@code {INT32, UNKNOWN}} report a conflict among the callers, when in fact the callers agree and one context did not resolve. The two
	 * call for different work: a genuine conflict is a fact about the program that no engine improvement removes, while an unresolved
	 * context is a precision gap whose repair collapses the set to one dtype and makes the parameter specifiable. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/969. The three dtype reasons are mutually exclusive, so at most
	 * one of them is reported.
	 * <p>
	 * Shared by the flat-parameter and container-element paths. They previously carried the predicate separately and so carried the same
	 * defect twice, which is the reason it lives here rather than at either call site.
	 *
	 * @param contexts The {@link TensorType}s observed for the parameter or element position across call contexts.
	 * @return A non-empty, ordered set holding {@link AbsenceReason#RECEIVES_NONE} when a context is {@code None}; one of
	 *         {@link AbsenceReason#HETEROGENEOUS_DTYPE} when two or more concrete dtypes conflict, {@link AbsenceReason#PARTIAL_DTYPE} when
	 *         exactly one concrete dtype appears alongside {@code UNKNOWN}, and {@link AbsenceReason#UNKNOWN_DTYPE} when contexts are
	 *         present and none resolved; and {@link AbsenceReason#HETEROGENEOUS_SPARSITY} when sparse and dense tensors are mixed. When
	 *         none of these holds, the set is {@link AbsenceReason#HETEROGENEOUS_SPARSITY} alone, the remaining reason {@code inferSpec}
	 *         bottoms for.
	 */
	public static Set<AbsenceReason> classifyDtypeBottoms(Set<TensorType> contexts) {
		Set<AbsenceReason> reasons = new LinkedHashSet<>();

		if (contexts.stream().anyMatch(TensorType::isNone))
			reasons.add(AbsenceReason.RECEIVES_NONE);

		List<TensorType> tensors = contexts.stream().filter(t -> !t.isNone()).toList();

		Set<DType> dtypes = tensors.stream().map(TensorType::getDType).collect(Collectors.toSet());
		boolean anyUnknown = dtypes.contains(DType.UNKNOWN);
		long concrete = dtypes.stream().filter(d -> d != DType.UNKNOWN).count();

		if (concrete > 1)
			reasons.add(AbsenceReason.HETEROGENEOUS_DTYPE);
		else if (concrete == 1 && anyUnknown)
			reasons.add(AbsenceReason.PARTIAL_DTYPE);
		else if (concrete == 0 && anyUnknown)
			reasons.add(AbsenceReason.UNKNOWN_DTYPE);

		boolean anySparse = tensors.stream().anyMatch(TensorType::isSparse);
		boolean allSparse = tensors.stream().allMatch(TensorType::isSparse);

		if ((anySparse && !allSparse) || reasons.isEmpty())
			reasons.add(AbsenceReason.HETEROGENEOUS_SPARSITY);

		return Collections.unmodifiableSet(reasons);
	}

	/**
	 * Reduces the multi-context set of {@link TensorType}s seen for a single parameter to a single {@link TensorType}. Three steps:
	 * <ol>
	 * <li><b>Dtype consensus.</b> If the per-context dtypes don't agree on a single value, return {@link Optional#empty} (the
	 * {@code |D| ≠ 1 ⇒ ⊥} branch). If the agreed dtype is {@code UNKNOWN} (dtype-⊤), also drop—pending #494, since {@code tf.UNKNOWN} isn't
	 * a valid runtime dtype for {@code tf.function(input_signature=...)}.
	 * <li><b>Rank consensus or shape-⊤.</b> If any context has {@code dims == null} (unknown rank) or the ranks disagree across contexts,
	 * emit a coarse {@code TensorType(dtype, null)} (shape-⊤). This is a valid, runtime-accepted signature.
	 * <li><b>Per-position consensus or wildcard.</b> For each dimension position, if all contexts agree on a concrete value, keep it;
	 * otherwise emit a {@link SymbolicDim}({@code "?"}) wildcard. A consensus {@link RaggedDim} is preserved (it drives
	 * {@link InputSignature#toTensorSpecList} to emit a {@code RaggedTensorSpec}); any other non-{@link NumericDim} context dim yields a
	 * wildcard at that position.
	 * </ol>
	 * <p>
	 * Visible (rather than {@code private}) so the reduction can be exercised directly with a hand-built context set, isolating algorithm
	 * behavior from upstream tensor-type precision. This is the only seam for branches that upstream cannot currently produce as a fixture
	 * (e.g., the dtype-⊤ singleton, <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/494">#494</a>);
	 * {@link #inferInputSignature()} cannot stand in because it requires a fully classified {@link Function}.
	 *
	 * @param contexts The non-empty set of {@link TensorType}s Ariadne associated with the parameter across call contexts.
	 * @return The reduced single {@link TensorType}, or {@link Optional#empty} for the dtype-⊥ and dtype-⊤ branches.
	 */
	public static Optional<TensorType> inferSpec(Set<TensorType> contexts) {
		// Step 1: dtype consensus. Walk the contexts; any disagreement drops the signature.
		DType dtype = null;
		for (TensorType t : contexts) {
			DType d = t.getDType();
			if (dtype == null)
				dtype = d;
			else if (!dtype.equals(d))
				// Heterogeneous dtype across contexts: drop the signature (the `|D| ≠ 1 ⇒ ⊥` branch).
				return Optional.empty();
		}
		if (dtype == null || dtype == DType.UNKNOWN)
			// Empty contexts (filtered upstream by `inferInputSignature`'s `contexts.isEmpty()` check) or dtype-⊤. The latter is a
			// conservative drop because `tf.UNKNOWN` isn't a valid runtime dtype for `input_signature`. Pending #494.
			return Optional.empty();

		// Sparseness consensus: a parameter must be uniformly sparse or uniformly dense across contexts. A `SparseTensorSpec` admits only
		// sparse tensors and a dense `TensorSpec` admits only dense tensors (#533), so a parameter that is sparse at some call sites and
		// dense at others has no single spec that accepts both layouts. Emitting either would reject traffic the function accepts, so the
		// conservative reduction is bottom—the same `|sparseness| ≠ 1 ⇒ ⊥` discipline the dtype axis uses above (#642).
		boolean anySparse = contexts.stream().anyMatch(TensorType::isSparse);
		boolean allSparse = contexts.stream().allMatch(TensorType::isSparse);
		if (anySparse && !allSparse)
			return Optional.empty();
		boolean sparse = allSparse;

		// Step 2: rank consensus or shape-⊤. If any context has shape = null or ranks disagree, emit `TensorType(dtype, null)`,
		// preserving the dtype axis even when the shape axis degrades.
		// `rank` uses -1 as a "not yet set" sentinel: dim list sizes are always non-negative, so the sentinel can't collide. A boxed
		// `Integer rank = null` would compile-fail under the bundle's strict null-analysis (-err:+nullAnalysis) on the auto-unboxing
		// sites below.
		int rank = -1;
		for (TensorType t : contexts) {
			List<Dimension<?>> dims = t.getDims();
			if (dims == null)
				return Optional.of(withSparseness(new TensorType(dtype, null), sparse));
			if (rank == -1)
				rank = dims.size();
			else if (rank != dims.size())
				return Optional.of(withSparseness(new TensorType(dtype, null), sparse));
		}

		// Step 3: per-dim consensus or wildcard. If all contexts agree on a concrete value at position j, keep it; else emit a
		// `SymbolicDim("?")` wildcard. `DynamicDim` and `RaggedDim` (typed sentinels shipped in Ariadne 0.45.0 per
		// https://github.com/wala/ML/issues/545 and https://github.com/ponder-lab/ML/issues/320) get explicit branches so future precision
		// improvements can refine each case independently—https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/524 routes
		// the `RaggedDim` branch to `RaggedTensorSpec` emission.
		List<Dimension<?>> shape = new ArrayList<>(rank);
		for (int j = 0; j < rank; j++) {
			Dimension<?> consensus = null;
			boolean disagreement = false;
			for (TensorType t : contexts) {
				Dimension<?> d = t.getDims().get(j);
				if (consensus == null)
					consensus = d;
				else if (!consensus.equals(d)) {
					disagreement = true;
					break;
				}
			}
			if (disagreement)
				shape.add(new SymbolicDim("?"));
			else if (consensus instanceof NumericDim)
				shape.add(consensus);
			else if (consensus instanceof DynamicDim)
				shape.add(new SymbolicDim("?"));
			else if (consensus instanceof RaggedDim)
				/*
				 * Preserve the ragged marker so the emission can produce a `RaggedTensorSpec` rather than a dense `TensorSpec` (#524). The
				 * position renders as `None` on the spec surface either way; the marker drives the spec-type choice in
				 * `InputSignature.toTensorSpecList`.
				 */
				shape.add(consensus);
			else
				shape.add(new SymbolicDim("?"));
		}

		return Optional.of(withSparseness(new TensorType(dtype, shape), sparse));
	}

	/**
	 * True iff {@code contexts} hold a tensor of unknown shape beside tensors that all have one known rank: the unknown-rank reduction
	 * {@link #inferSpec} makes of them is due to the unresolved contexts alone (#1150). {@code None} members are left out, since they have
	 * no shape and block the parameter on their own.
	 *
	 * @param contexts The {@link TensorType}s observed for a parameter across call contexts.
	 * @return True iff some context has unknown dimensions and the others agree on a single rank, of which there is at least one.
	 */
	public static boolean isPartialRank(Set<TensorType> contexts) {
		List<TensorType> tensors = contexts.stream().filter(t -> !t.isNone()).toList();
		Set<Integer> ranks = tensors.stream().map(TensorType::getDims).filter(Objects::nonNull).map(List::size).collect(Collectors.toSet());
		return ranks.size() == 1 && tensors.stream().anyMatch(t -> t.getDims() == null);
	}

	/**
	 * Returns the sparse view of the given {@link TensorType} when {@code sparse} is true, otherwise the type unchanged. Used by
	 * {@link #inferSpec} to carry a sparse-layout consensus onto the reduced type so {@link InputSignature#toTensorSpecList} emits a
	 * {@code SparseTensorSpec} (#533).
	 *
	 * @param type The reduced {@link TensorType}.
	 * @param sparse True iff the parameter's contexts agreed it is sparse.
	 * @return The sparse view when {@code sparse}, otherwise {@code type}.
	 */
	private static TensorType withSparseness(TensorType type, boolean sparse) {
		return sparse ? type.asSparse() : type;
	}

	private boolean hasTensorContext() {
		String functionName = this.getSimpleName();
		boolean matches = functionName.matches(FUNCTION_NAME_CONTEXT_REGEX);

		// if we have a match and it's a functor.
		if (matches && (functionName.equals("call") || functionName.equals("__call__"))) {
			// check that we inherit from tf.keras.Model.
			FunctionDef functionDef = this.getFunctionDefinition().getFunctionDef();

			if (functionDef.parent instanceof ClassDef) {
				Set<String> parentNames = this.getAllClassParentNames(true);

				if (parentNames.stream().filter(pn -> pn.equals("Model")).findAny().isPresent())
					return true;
			}

			return false;
		}

		return matches;
	}

	/**
	 * Names of the parameters Keras itself supplies to a {@code call} override through {@code Layer.__call__} on every invocation
	 * ({@code training}, {@code mask}): the framework contract on {@code Layer.call}. No source-visible call site passes them, so call-site
	 * examination cannot establish they are supplied (#881).
	 */
	private static final Set<String> KERAS_FRAMEWORK_SUPPLIED_PARAMETER_NAMES = Set.of("training", "mask");

	/**
	 * True iff this function is a {@code call} override of a Keras model or layer subclass: a method named {@code call} whose enclosing
	 * class the engine's class hierarchy resolves to a subclass of Keras's {@code Layer} or {@code Model}
	 * ({@link #computeExtendsKerasCallableClass(CallGraph)}, issue 1099). The engine's hierarchy is the only source: a base is not matched
	 * by its name, so a program-defined class named {@code Layer} or {@code Model} is not a Keras base
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1107).
	 *
	 * @return True iff this function is a {@code call} override of a Keras model or layer subclass.
	 */
	private boolean isKerasCallOverride() {
		if (!"call".equals(this.getSimpleName()) || !(this.getFunctionDefinition().getFunctionDef().parent instanceof ClassDef))
			return false;

		return this.extendsKerasCallableClass;
	}

	private Set<String> getAllClassParentNames(boolean onlyLastSegment) {
		Set<String> ret = new HashSet<>();
		SimpleNode node = this.getFunctionDefinition().getFunctionDef().parent;

		if (node instanceof ClassDef) {
			ClassDef def = (ClassDef) node;

			PySelection selection = null;
			try {
				selection = Util.getSelection(def.name, getContainingDocument());
			} catch (NoTextSelectionException e) {
				LOG.info("Can't get class parent names for: " + this + " with enclosing class: " + def + " with name:" + def.name, e);
			}

			if (selection != null) {
				RefactoringRequest request = new RefactoringRequest(getContainingFile(), selection, getNature());
				IPyRefactoring2 refactoring = (Refactorer) AbstractPyRefactoring.getPyRefactoring();
				HierarchyNodeModel hierarchyNode;

				synchronized (Util.PYDEV_LOCK) {
					// As in `Util.getDeclaringModuleName()`: the count is per thread, and the lookup runs on this one (issue 1121).
					long lostAnswers = AbstractShell.getLostAnswerCount();
					hierarchyNode = refactoring.findClassHierarchy(request, true);

					if (AbstractShell.getLostAnswerCount() != lostAnswers)
						throw new LostPyDevAnswerError("class hierarchy", NodeUtils.getRepresentationString(def),
								this.getContainingModuleName(), this.getContainingFile(), this.getProject());
				}

				if (hierarchyNode != null)
					return getAllParentNames(hierarchyNode, onlyLastSegment);
			}

			// otherwise, just traverse the base in this AST node.
			ret.addAll(NodeUtils.getParentNames(def, onlyLastSegment));
		}

		return ret;
	}

	public boolean isHybridizationAvailable() {
		return RefactoringAvailabilityTester.isHybridizationAvailable(this.getFunctionDefinition().getFunctionDef());
	}

	/**
	 * Returns true iff this {@link Function} represents an instance method.
	 *
	 * @return True iff this {@link Function} is an instance method.
	 */
	public boolean isMethod() {
		List<Parameter> parameters = this.getParameters();
		return parameters.size() >= 1 && parameters.get(0).isSelf();
	}

	protected void setHasPythonSideEffects(Boolean hasPythonSideEffects) {
		assert this.hasPythonSideEffects == null : "Can only set side-effects once.";
		assert hasPythonSideEffects == null || this.getStatus().getEntryMatchingCode(PLUGIN_ID,
				PreconditionFailure.UNDETERMINABLE_SIDE_EFFECTS.getCode()) == null : "Can't set side-effects if they are undeterminable.";

		this.hasPythonSideEffects = hasPythonSideEffects;
	}

	protected void setHybrid(Boolean hybrid) {
		this.hybrid = hybrid;
	}

	protected void setRecursive(Boolean recursive) {
		this.recursive = recursive;
	}

	protected void setPassingPrecondition(PreconditionSuccess passingPrecondition) {
		this.passingPrecondition = passingPrecondition;
	}

	public void setRefactoring(Refactoring refactoring) {
		this.refactoring = refactoring;
	}

	@Override
	public String toString() {
		return this.getIdentifier() + "()";
	}

	public boolean willDehybridize() {
		return this.getTransformations().contains(CONVERT_TO_EAGER);
	}

	/**
	 * Returns true iff the given transformation is applied to this function by the refactoring: it is selected, and the function fails no
	 * precondition, which is what puts it among the processor's optimizable functions.
	 *
	 * @param transformation The transformation in question.
	 * @return True iff the refactoring applies the given transformation to this function.
	 */
	private boolean appliesTransformation(Transformation transformation) {
		// Mirrors HybridizeFunctionRefactoringProcessor.getOptimizableFunctions, which transforms the functions with no error status.
		return this.getTransformations().contains(transformation) && !this.getStatus().hasError();
	}

	/**
	 * Returns true iff this function is a candidate for an {@code input_signature}: one that can carry a signature, whether or not the
	 * refactoring gives it one (#1400). That holds when all of these do:
	 * <ol>
	 * <li>It is left decorated with {@code @tf.function} after the refactoring ({@link #isDecoratedAfterRefactoring()}, #1167).</li>
	 * <li>Each parameter other than {@code self} and those declaring a default is a tensor or a container of tensors
	 * ({@link Parameter#isTensor()}), or receives only values TensorFlow converts to tensors: Python {@code int}, {@code float},
	 * {@code bool} or {@code str} values, or lists of numbers, nested ones included when not ragged
	 * ({@link #computeConvertibleParameters}).</li>
	 * <li>It declares no {@code **kwargs} parameter that a keyword argument may reach: Keras's own {@code training} for a layer's
	 * {@code call}, or otherwise a caller's keyword that no named parameter takes, or an unpacked mapping
	 * ({@link #mayReceiveVariableKeywordArgument()}, #1397).</li>
	 * <li>It declares no keyword-only parameter without a default value, which TensorFlow rejects beside any {@code input_signature}.</li>
	 * </ol>
	 * The conditions say what can be refactored; the preconditions still decide what is. As in the evaluator's hybridization candidate
	 * filter, a fact the analysis leaves unknown counts against the function.
	 *
	 * @return True iff this function is an input-signature candidate.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1400">Issue 1400</a>
	 */
	public boolean isSignatureCandidate() {
		if (!this.isDecoratedAfterRefactoring() || this.mayReceiveVariableKeywordArgument())
			return false;

		for (Parameter param : this.getParameters()) {
			if (param.isSelf() || param.hasDefault())
				continue;

			if (param.isKeywordOnly())
				return false;

			if (!TRUE.equals(param.isTensor()) && !TRUE.equals(this.convertibleParameters.get(param)))
				return false;
		}

		return true;
	}

	/**
	 * Returns true iff this function declares a positional parameter, other than {@code self}, that has no default value and is not
	 * classified as a tensor, so that whether it is an input-signature candidate depends on what that parameter receives (#1400).
	 *
	 * @return True iff some required, positional, non-{@code self} parameter is not known to be a tensor.
	 */
	public boolean hasRequiredNonTensorParameter() {
		return this.getParameters().stream()
				.anyMatch(p -> !p.isSelf() && !p.isKeywordOnly() && !p.hasDefault() && !TRUE.equals(p.isTensor()));
	}

	/**
	 * Returns true iff this function is left decorated with {@code @tf.function} after the refactoring: it is converted to hybrid, or it is
	 * already hybrid and stays hybrid, whether it is reconfigured or kept as it is because a precondition fails. A function converted to
	 * eager and an eager function left eager are not (#1167). A function whose hybridity is unknown ({@link #isHybrid()} is {@code null})
	 * is not either, which is conservative: it is counted only once it is known to be decorated.
	 *
	 * @return True iff this function is decorated with {@code @tf.function} after the refactoring.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1167">Issue 1167</a>
	 */
	private boolean isDecoratedAfterRefactoring() {
		if (this.appliesTransformation(CONVERT_TO_HYBRID))
			return true;

		return TRUE.equals(this.isHybrid()) && !this.appliesTransformation(CONVERT_TO_EAGER);
	}

	/**
	 * Returns true iff the refactoring converts this function to hybrid and the decorator it writes carries an inferred
	 * {@code input_signature} (#1167). Decided by the same emission check {@link #convertToHybrid()} writes the keyword through
	 * ({@link #inputSignatureKeyword(Optional, ImportContext)} under the file's emission import context), so a signature that was inferred
	 * but is out of scope under the file's import shape, or that was withheld, does not count. The check runs over the memoized signature
	 * ({@link #getInferredInputSignature()}) and never triggers inference, so this leaves the function's status untouched; a function
	 * converted to hybrid with inference on computed that signature while its preconditions were checked.
	 *
	 * @return True iff the decorator added to this function carries an {@code input_signature}.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1167">Issue 1167</a>
	 */
	public boolean isHybridizedWithInputSignature() {
		if (!this.appliesTransformation(CONVERT_TO_HYBRID) || !this.getInferInputSignatures())
			return false;

		Optional<InputSignature> signature = this.getInferredInputSignature();
		return inputSignatureKeyword(signature, this.emissionImportContext(() -> signature)).isPresent();
	}

	/**
	 * The deletions of supplied default arguments that accompany the inferred signature {@link #transform()} wrote, which may lie in other
	 * files (#1323). Empty unless a signature omitting such a parameter was written, so a deletion never applies without the signature that
	 * needs it, and the signature is inferred only once every deletion is located.
	 *
	 * @return The deletions, to apply with this function's edits.
	 */
	public List<SuppliedDefaultDeletion.Deletion> getEmittedSuppliedDefaultDeletions() {
		return this.inferredSignatureEmitted ? this.suppliedDefaultDeletions : List.of();
	}

	/**
	 * Adds an INFO per parameter whose supplied defaults the decorator of this function's conversion deletes, naming each call whose
	 * argument goes (#1323), so an analysis that writes no change still shows the call sites its signature rewrites. Nothing is added
	 * unless that decorator carries the inferred signature needing the deletions ({@link #isHybridizedWithInputSignature()}), so a
	 * signature inferred and then withheld, or unwritable under the file's imports, names no deletion. To be called once the function's
	 * preconditions are checked.
	 */
	public void reportSuppliedDefaultDeletions() {
		if (this.deletedDefaultParameters.isEmpty() || !this.isHybridizedWithInputSignature())
			return;

		for (Parameter param : this.deletedDefaultParameters)
			this.addInfo(INPUT_SIGNATURE_INFERENCE, "Parameter `" + param.getName() + "` of `" + this
					+ "` has a default value, and every caller passing it passes the default, "
					+ "so it is left out of the input signature and the argument is deleted at " + param.getSuppliedDefaultDeletion()
							.deletions().stream().map(SuppliedDefaultDeletion.Deletion::location).collect(Collectors.joining(", "))
					+ ".");
	}

	public List<TextEdit> transform() throws BadLocationException, MalformedTreeException, NoTextSelectionException,
			AmbiguousDeclaringModuleException, NoDeclaringModuleException {
		List<TextEdit> ret = new ArrayList<>();
		Set<Transformation> transformations = this.getTransformations();

		for (Transformation transformation : transformations) {
			switch (transformation) {
			case CONVERT_TO_HYBRID:
				ret.addAll(this.convertToHybrid());
				break;
			case CONVERT_TO_EAGER:
				ret.addAll(this.convertToEager());
				break;
			case RECONFIGURE:
				ret.addAll(this.reconfigure());
				break;
			default:
				throw new IllegalStateException();
			}
		}

		return ret;
	}

	private List<TextEdit> convertToEager()
			throws NoTextSelectionException, BadLocationException, AmbiguousDeclaringModuleException, NoDeclaringModuleException {
		assert this.hybridDecorator != null : "Already eager.";

		// there can be more than one.
		List<TextEdit> ret = new ArrayList<>();

		FunctionDefinition functionDefinition = this.getFunctionDefinition();
		FunctionDef functionDef = functionDefinition.getFunctionDef();

		for (decoratorsType decorator : functionDef.decs) {
			// The hybridization decorator may be spelled through an alias of tf.function, whose FQN isn't tf.function's (issue 1364).
			if (decorator == this.hybridDecorator || this.getFQN(decorator, null).equals(TF_FUNCTION_FQN)) {
				IDocument doc = this.getContainingDocument();
				int offset = getOffset(doc, decorator);
				String fullRepresentationString = getFullRepresentationString(decorator.func);
				int length = fullRepresentationString.length() + 1;

				// A called decorator (`@tf.function(...)`) carries an argument list past its name; `getFullRepresentationString`
				// yields only the dotted name, so extend the span through the matching close bracket. Otherwise the delete strips
				// just `@tf.function` and orphans the arguments as an invalid bare `(...)` (issue #681). A bare `@tf.function` has no
				// `(` here, so its span is unchanged.
				int afterName = offset + length;
				if (afterName < doc.getLength() && doc.getChar(afterName) == '(') {
					int depth = 0;
					int end = afterName;
					for (; end < doc.getLength(); end++) {
						char c = doc.getChar(end);
						if (c == '(' || c == '[' || c == '{')
							++depth;
						else if (c == ')' || c == ']' || c == '}') {
							--depth;
							if (depth == 0)
								break;
						}
					}
					length = end - offset + 1;
				}

				int newline = offset + length;
				char charAtEnd = doc.getChar(newline);

				// is the decorator on its own line?
				if (charAtEnd == '\n') {
					++length; // also remove the newline.

					// also remove the preceding text.
					int lineBeginOffset = offset - functionDef.beginColumn + 1;
					offset = lineBeginOffset;
					length += functionDef.beginColumn - 1;
				}

				TextEdit edit = new DeleteEdit(offset, length);
				MultiTextEdit mte = new MultiTextEdit();
				mte.addChild(edit);
				ret.add(mte);
			}
		}

		return ret;
	}

	/**
	 * Returns this function's outermost {@code @tf.custom_gradient} decorator, if any.
	 *
	 * @return The outermost decorator resolving to {@code tf.custom_gradient}, or empty when there is none or none resolves.
	 */
	private Optional<decoratorsType> getCustomGradientDecorator() {
		decoratorsType[] decs = this.getFunctionDefinition().getFunctionDef().decs;

		if (decs != null)
			for (decoratorsType decorator : decs)
				try {
					if (TF_CUSTOM_GRADIENT_FQN.equals(this.getFQN(decorator, null)))
						return Optional.of(decorator);
				} catch (BadLocationException | AmbiguousDeclaringModuleException | NoDeclaringModuleException
						| NoTextSelectionException e) {
					// Best effort, as in `getDecoratorNames()`. The processor runs `computeHybridization()` first, which resolves the
					// same decorator, but a lookup can fail here alone (e.g., when this is reached without it, or the lookup isn't
					// repeatable), so record it too; the decorator is recorded once either way (#1121).
					LOG.warn("Can't get name of decorator: " + decorator, e);
					this.addUnresolvedDecorator(decorator, e);
				}

		return Optional.empty();
	}

	/**
	 * Returns true iff a decorator other than {@code tf.custom_gradient} sits between this function's {@code @tf.function} and its
	 * definition (#1046). For a hybrid function, those are the decorators beneath its {@code @tf.function}. For an eager one, the added
	 * decorator goes on the definition, unless the function carries {@code tf.custom_gradient}, in which case it goes above the outermost
	 * one (#996), and the decorators beneath that one count. A decorator whose name can't be resolved counts, since nothing then shows it
	 * passes its arguments through.
	 *
	 * @return True iff a decorator intervenes between the hybridization decorator and the definition.
	 */
	public boolean hasInterveningDecorator() {
		decoratorsType[] decs = this.getFunctionDefinition().getFunctionDef().decs;

		if (decs == null)
			return false;

		decoratorsType outer = this.hybridDecorator != null ? this.hybridDecorator : this.getCustomGradientDecorator().orElse(null);

		if (outer == null)
			return false;

		for (int i = Arrays.asList(decs).indexOf(outer) + 1; i < decs.length; i++)
			try {
				if (!TF_CUSTOM_GRADIENT_FQN.equals(this.getFQN(decs[i], null)))
					return true;
			} catch (BadLocationException | AmbiguousDeclaringModuleException | NoDeclaringModuleException | NoTextSelectionException e) {
				LOG.warn("Can't get name of decorator: " + decs[i] + "; counting it as intervening.", e);
				this.addUnresolvedDecorator(decs[i], e); // As in `getCustomGradientDecorator()`.
				return true;
			}

		return false;
	}

	/**
	 * Returns true iff this function is a method whose first argument is bound, an instance method or a {@code classmethod}, and is
	 * decorated with {@code tf.custom_gradient}. Such a method fails under {@code tf.function} in either decorator order (#1000). The
	 * predicate is structural (defined directly in a class body and not a {@code staticmethod}), so it holds whether or not the analysis
	 * reaches the method; the eager decline is still reported only for a method the analysis reaches.
	 * <p>
	 * Being structural, it misreads a few spellings. It declines, conservatively, a method that would work hybridized above
	 * {@code tf.custom_gradient}: one made static by a later {@code m = staticmethod(m)}, by an alias ({@code sm = staticmethod; @sm}), or
	 * by {@code @builtins.staticmethod}, since it compares the decorator's spelling with {@code staticmethod}. It misses a module-level
	 * {@code tf.custom_gradient} function bound to a class afterwards ({@code C.m = f}), which is then hybridized although {@code C().m(x)}
	 * raises.
	 *
	 * @return True iff this is a bound {@code tf.custom_gradient} method.
	 */
	public boolean isBoundCustomGradientMethod() {
		FunctionDef def = this.getFunctionDefinition().getFunctionDef();

		if (!(def.parent instanceof ClassDef) || this.getCustomGradientDecorator().isEmpty())
			return false;

		if (def.decs != null)
			for (decoratorsType decorator : def.decs)
				if ("staticmethod".equals(NodeUtils.getRepresentationString(decorator.func)))
					return false;

		return true;
	}

	/**
	 * The bare TensorFlow names an auto-injected {@code from tensorflow import ...} line brings into scope for this function's file:
	 * {@code function}, always, and, when input-signature emission applies, the spec-type constructors and dtype constants of every
	 * signature the file's transformed functions need. This function's own signature is always included; the others come from
	 * {@link #planAutoInjectedImports}, when it ran (#588). The names are ordered deterministically, {@code function} first.
	 *
	 * @return The names the injected line imports.
	 */
	private Set<String> namesToInject() {
		return this.namesToInject(() -> this.inferInputSignature().signature());
	}

	/**
	 * The names {@link #namesToInject()} returns, with this function's own signature read from the given supplier, which is consulted only
	 * when input-signature emission applies.
	 *
	 * @param ownSignature Supplies this function's own signature.
	 * @return The names the injected line imports.
	 */
	private Set<String> namesToInject(Supplier<Optional<InputSignature>> ownSignature) {
		// `function` is always needed for a fresh decorator and is kept for a reconfigured one too, so the per-file record serves either.
		// When input-signature emission applies, also bring the signature's spec-type constructors (`TensorSpec`, and `RaggedTensorSpec`
		// for a ragged parameter) and dtype constants into scope so the emission proceeds unqualified rather than being skipped.
		Set<String> names = new LinkedHashSet<>();
		names.add("function");

		if (this.getInferInputSignatures()) {
			/*
			 * Union this function's spec-type and dtype names with those of every other transformed function in the file (pre-computed by
			 * `planAutoInjectedImports`), so the single injected import line brings every function's names into scope rather than only the
			 * first-processed function's (#588). The spec-type names are the signature's own `requiredSpecTypeNames` rather than a
			 * hardcoded `TensorSpec`, so a ragged parameter brings `RaggedTensorSpec` into scope and its signature emits unqualified rather
			 * than being gated off (#524). Falls back to this function's own names when no plan was computed (e.g. a direct `transform()`
			 * without the processor's pre-pass).
			 */
			File file = this.getContainingFile();
			SortedSet<String> specTypeNames = new TreeSet<>();
			SortedSet<String> dtypeNames = new TreeSet<>();
			ownSignature.get().ifPresent(sig -> {
				specTypeNames.addAll(sig.requiredSpecTypeNames());
				dtypeNames.addAll(sig.requiredDTypeNames());
			});

			Set<String> plannedSpecTypeNames = fileInferredSpecTypeNames.get(file);
			if (plannedSpecTypeNames != null)
				specTypeNames.addAll(plannedSpecTypeNames);

			Set<String> plannedDTypeNames = fileInferredDTypeNames.get(file);
			if (plannedDTypeNames != null)
				dtypeNames.addAll(plannedDTypeNames);

			if (!dtypeNames.isEmpty()) {
				names.addAll(specTypeNames);
				names.addAll(dtypeNames);
			}
		}

		return names;
	}

	/**
	 * Auto-injects a {@code from tensorflow import ...} line into a file that reaches TensorFlow through no import of its own, as when
	 * {@code tf} arrives by a star import from another module, and returns the import context the line establishes. The first function
	 * transformed in the file fixes the injected line and records which names it brings into scope; later functions in the same file reuse
	 * that record rather than injecting again (#574). The fresh-decorator path ({@link #convertToHybrid()}) and the reconfiguration path
	 * ({@link #reconfigure()}) share it (issue 1018), so a file mixing both injects once.
	 * <p>
	 * Emission is reachable iff the function's required names are among those the injected line brought into scope. The
	 * {@link #computeInputSignatureKeyword(ImportContext)} gate enforces that, so a later function needing a dtype the first did not inject
	 * is skipped rather than given a decorator that raises {@code NameError}.
	 *
	 * @param doc The containing document.
	 * @param edits The edits to add the injected line to, when this call injects it.
	 * @return The unqualified import context the injected (or previously injected) line establishes.
	 * @throws BadLocationException If the insertion line cannot be resolved.
	 */
	private ImportContext injectImport(IDocument doc, List<TextEdit> edits) throws BadLocationException {
		File file = this.getContainingFile();
		Set<String> injectedNames = autoInjectedImportNames.get(file);

		if (injectedNames == null) {
			Set<String> names = this.namesToInject();
			int line = getLineToInsertImport(doc);
			int lineOffset = doc.getLineOffset(line);

			MultiTextEdit mte = new MultiTextEdit();
			mte.addChild(new InsertEdit(lineOffset, "from tensorflow import " + String.join(", ", names) + "\n"));
			edits.add(mte);
			autoInjectedImportNames.put(file, names);
			injectedNames = names;
		}

		return new ImportContext("", false, injectedNames);
	}

	/**
	 * The import context under which this function's emitted names would be written: the file's own TensorFlow import shape or, when the
	 * file has none, the one {@link #injectImport(IDocument, List)} establishes, from the line already injected into the file or the line
	 * it would inject.
	 *
	 * @return The import context for emission.
	 */
	private ImportContext emissionImportContext() {
		return this.emissionImportContext(() -> this.inferInputSignature().signature());
	}

	/**
	 * The import context {@link #emissionImportContext()} returns, with this function's own signature read from the given supplier.
	 *
	 * @param ownSignature Supplies this function's own signature, for the names an injected line would bring into scope.
	 * @return The import context for emission.
	 */
	private ImportContext emissionImportContext(Supplier<Optional<InputSignature>> ownSignature) {
		ImportContext ctx = getImportContext(this.getContainingDocument());

		if (ctx != null)
			return ctx;

		Set<String> injectedNames = autoInjectedImportNames.get(this.getContainingFile());
		return new ImportContext("", false, injectedNames != null ? injectedNames : this.namesToInject(ownSignature));
	}

	private List<TextEdit> convertToHybrid() throws BadLocationException {
		assert this.hybridDecorator == null : "Already hybrid.";

		List<TextEdit> ret = new ArrayList<>();

		FunctionDefinition functionDefinition = this.getFunctionDefinition();
		FunctionDef functionDef = functionDefinition.getFunctionDef();

		IDocument doc = this.getContainingDocument();

		// The decorator goes on the line of the `def`, innermost, except above the outermost `@tf.custom_gradient`: beneath it, a Keras
		// layer calling the function can no longer infer its output shape, while above it the shape, the call and the gradient all work
		// (#996). Decorators above that one, such as `@staticmethod`, stay above.
		SimpleNode anchor = this.getCustomGradientDecorator().<SimpleNode>map(d -> d).orElse(functionDef);
		int offset = getOffset(doc, anchor);
		int lineBeginOffset = doc.getLineOffset(doc.getLineOfOffset(offset));

		String precedingText = doc.get(lineBeginOffset, offset - lineBeginOffset);

		ImportContext ctx = getImportContext(doc);

		if (ctx == null)
			// No TensorFlow import in scope: auto-inject one (#574).
			ctx = this.injectImport(doc, ret);

		// Compose the whole decorator into one InsertEdit rather than three same-offset ones, so correctness doesn't depend on Eclipse
		// sequencing zero-length same-offset edits by add-order (#575). Wrap it in a MultiTextEdit (a container) so every element of
		// `ret` is a container: the processor builds the per-file TextChange by making the first edit the root and adding the rest as
		// children, which requires the root to accept children.
		String decorator = "@" + ctx.prefix() + "function" + this.addInputSignature(ctx).orElse("") + "\n" + precedingText;
		MultiTextEdit mte = new MultiTextEdit();
		mte.addChild(new InsertEdit(offset, decorator));
		ret.add(mte);

		return ret;
	}

	/**
	 * Reconfigures this already-hybrid function's {@code @tf.function} decorator to carry the inferred {@code input_signature} (the
	 * {@code RECONFIGURE} transformation). {@link #check()} selects {@code RECONFIGURE} for a decorator with no {@code input_signature},
	 * which gains the inferred one, and for one whose literal signature is strictly broader than the inferred one and whose narrowing no
	 * precondition declines ({@link PreconditionSuccess#P5}), whose literal is replaced by the inferred one (issue 808). A tighter or
	 * incomparable signature is never rewritten, since the rewrite would repair a nonconforming call rather than preserve behavior. Reuses
	 * the existing import-shape resolution ({@link #getImportContext(IDocument)}) and emission gate
	 * ({@link #computeInputSignatureKeyword(ImportContext)} / {@link #addInputSignature(ImportContext)}). A decorator can reference
	 * TensorFlow through a name the file doesn't import itself, such as a {@code tf} arriving by a star import, in which case
	 * {@code getImportContext} finds nothing and a {@code from tensorflow import ...} line is injected, as for a fresh decorator (issue
	 * 1018). When the signature's names are not reachable under the file's import shape (e.g. {@code from tensorflow import function}
	 * without {@code TensorSpec}), the gate yields no keyword and the decorator is left unchanged, matching {@link #convertToHybrid()}'s
	 * silent skip. The injected import is added to the returned edits before that gate runs, so when the gate declines in a file that has
	 * no TensorFlow import of its own (a narrowing whose literal span can't be resolved, or a direct {@code transform()} without
	 * {@link #planAutoInjectedImports}'s pre-pass), the edits inject the import with no decorator change. {@link #check()} selects
	 * {@code RECONFIGURE} only when the gate passes, so through the processor this arises only for an unresolvable literal span.
	 *
	 * @return The edits adding {@code input_signature=[...]} to the decorator or replacing its broader literal, preceded by the injected
	 *         import when the file has none; an empty list when the file has its own import and emission is gated out.
	 * @throws BadLocationException If a document offset cannot be resolved.
	 */
	private List<TextEdit> reconfigure() throws BadLocationException {
		assert this.hybridDecorator != null : "Not hybrid.";

		List<TextEdit> ret = new ArrayList<>();

		IDocument doc = this.getContainingDocument();
		ImportContext fileContext = getImportContext(doc);

		// A decorator that reaches TensorFlow only through another module, such as by a star import, leaves the file with no import of its
		// own to qualify the emitted names with; inject one, as a fresh decorator does (issue 1018).
		final ImportContext ctx = fileContext != null ? fileContext : this.injectImport(doc, ret);

		if (this.getHybridizationParameters() != null && this.getHybridizationParameters().hasInputSignatureParam()) {
			// Narrowing path (P5, issue 808): replace the supplied literal signature in place with the inferred one. Only a literal is
			// narrowed (a named signature declines in `check`), so the node is the list or tuple itself.
			exprType suppliedNode = this.getHybridizationParameters().getSuppliedInputSignatureNode();
			assert suppliedNode instanceof org.python.pydev.parser.jython.ast.List
					|| suppliedNode instanceof Tuple : "Only a literal input signature is narrowed (issue 808).";

			Optional<String> replacement = this.inferInputSignature().signature().map(sig -> sig.toTensorSpecList(ctx.prefix()));
			int[] span = literalSpan(doc, suppliedNode);

			if (replacement.isPresent() && span != null)
				ret.add(new ReplaceEdit(span[0], span[1] - span[0], replacement.get()));

			return ret;
		}

		decoratorsType decorator = this.hybridDecorator;

		// Offset just past the decorator name (e.g. just past `function` in `@tf.function`). Mirrors `convertToEager`'s proven offset
		// computation: the `decoratorsType` node begins at `@`, and `getFullRepresentationString(decorator.func)` yields the dotted name
		// without arguments for both the bare and called forms (the trailing `+ 1` accounts for the leading `@`). The inner `func` expr's
		// own position is unreliable for decorators, so it is not used directly.
		int afterName = getOffset(doc, decorator) + getFullRepresentationString(decorator.func).length() + 1;

		MultiTextEdit mte = new MultiTextEdit();

		if (decorator.func instanceof Call) {
			// `@tf.function(...)`: append `input_signature=...` at the END of the existing argument list, just before the matching close
			// parenthesis. A trailing keyword argument is always valid Python, whereas front-insertion would place the keyword before any
			// existing positional argument (e.g. `@tf.function(None)`), producing a syntax error. Handles the empty-parentheses
			// (`@tf.function()`) and non-empty (`@tf.function(reduce_retracing=True)`) forms uniformly.
			//
			// An existing `reduce_retracing` (or its deprecated alias `experimental_relax_shapes`) is kept on purpose. Under a signature
			// it has no effect: in TensorFlow 2.9.3, the flag's only use is the cache-key generalization at `function.py:2707` (in
			// `tensorflow/python/eager`), guarded by `self._reduce_retracing and self.input_signature is None`. So removing it would be
			// an edit that changes nothing, while keeping it preserves the developer's retracing behavior should the signature later be
			// dropped. That reading covers 2.9.3 only.
			Call call = (Call) decorator.func;

			// Find the open parenthesis, tolerating any whitespace between the callee and `(`.
			int parenOffset = afterName;
			while (parenOffset < doc.getLength() && doc.getChar(parenOffset) != '(')
				++parenOffset;

			// Find the matching close parenthesis by tracking bracket nesting from the open parenthesis (assumes no `)` inside a string
			// argument, which `@tf.function` decorators do not use in practice).
			int depth = 0;
			int closeOffset = parenOffset;
			for (; closeOffset < doc.getLength(); closeOffset++) {
				char c = doc.getChar(closeOffset);
				if (c == '(' || c == '[' || c == '{')
					++depth;
				else if (c == ')' || c == ']' || c == '}') {
					--depth;
					if (depth == 0)
						break;
				}
			}

			boolean hasArguments = (call.args != null && call.args.length > 0) || (call.keywords != null && call.keywords.length > 0)
					|| call.starargs != null || call.kwargs != null;

			// Insertion point is just before the matching close parenthesis; captured as effectively final for the lambda below.
			final int insertOffset = closeOffset;

			this.computeInputSignatureKeyword(ctx).ifPresent(kw -> {
				mte.addChild(new InsertEdit(insertOffset, hasArguments ? ", " + kw : kw));
				this.inferredSignatureEmitted = true;
			});
		} else
			// Bare `@tf.function` (no parentheses): append a parenthesized argument list right after the decorator name. This is the
			// argless-existing-decorator sub-case `addInputSignature` is documented to serve.
			this.addInputSignature(ctx).ifPresent(s -> mte.addChild(new InsertEdit(afterName, s)));

		if (mte.hasChildren())
			ret.add(mte);

		return ret;
	}

	/**
	 * The text span of a list or tuple literal in the document: from its opening bracket through its matching closing bracket. PyDev
	 * positions both a list and a parenthesized tuple at their opening bracket. Bracket nesting is tracked without regard to string
	 * literals, so a bracket inside a string can end the span early; the narrowing declines any literal containing a quote for that reason
	 * ({@link #narrowingWouldDropSpecText}).
	 *
	 * @param doc The document.
	 * @param node The list or tuple literal.
	 * @return The start and end offsets (end exclusive), or {@code null} if the node does not start at a bracket or no balanced pair is
	 *         found.
	 * @throws BadLocationException If an offset cannot be resolved.
	 */
	private static int[] literalSpan(IDocument doc, exprType node) throws BadLocationException {
		int start = getOffset(doc, node);

		if (start < 0 || start >= doc.getLength() || doc.getChar(start) != '[' && doc.getChar(start) != '(')
			return null;

		int depth = 0;

		for (int offset = start; offset < doc.getLength(); offset++) {
			char c = doc.getChar(offset);

			if (c == '(' || c == '[' || c == '{')
				++depth;
			else if (c == ')' || c == ']' || c == '}') {
				--depth;

				if (depth == 0)
					return new int[] { start, offset + 1 };
			}
		}

		return null;
	}

	/**
	 * The TensorFlow import shape observed in a Python source file, carrying the prefix to use when referring to TensorFlow names, whether
	 * {@code TensorSpec} is reachable in the file's namespace, and which other names are reachable under the prefix. The two empty-prefix
	 * shapes ({@code from tensorflow import *} and {@code from tensorflow import function}) differ on the latter two: the wildcard form
	 * pulls all public names into scope (including {@code TensorSpec} and every dtype constant), while the named-import form brings only
	 * the explicitly listed names.
	 *
	 * @param prefix The TensorFlow module prefix (e.g., {@code "tf."}, {@code "tensorflow."}, or {@code ""}).
	 * @param allNamesReachable True iff every TensorFlow name (including all dtype constants) is reachable under the {@code prefix} without
	 *        an additional import—the case for qualified ({@code import tensorflow [as X]}) and wildcard ({@code from tensorflow import *})
	 *        shapes. False for the named-import shape, where only {@code namedImports} are in scope.
	 * @param namedImports The bare names brought into scope by a {@code from tensorflow import ...} statement; consulted only when
	 *        {@code allNamesReachable} is false.
	 */
	private record ImportContext(String prefix, boolean allNamesReachable, Set<String> namedImports) {

		/**
		 * Whether the bare TensorFlow name {@code name} (e.g., a dtype constant like {@code "float32"}) can be referenced as
		 * {@code prefix + name} without an additional import. Qualified and wildcard shapes ({@code allNamesReachable}) bring every name
		 * into scope; a named {@code from tensorflow import ...} brings only the explicitly listed {@link #namedImports}.
		 *
		 * @param name The bare TensorFlow name to test.
		 * @return True iff {@code name} is reachable under this import shape.
		 */
		boolean nameReachable(String name) {
			return this.allNamesReachable() || this.namedImports().contains(name);
		}
	}

	/**
	 * Returns the {@code input_signature=[tfPrefix + "TensorSpec(...)", ...]} keyword argument when the flag is on and the inference
	 * produces a signature whose names are all reachable under the import context. Returns {@link Optional#empty} otherwise (flag off, no
	 * signature, a required spec-type constructor not reachable, or a required dtype constant not reachable). The keyword text only;
	 * callers handle the surrounding syntax (parenthesization via {@link #addInputSignature(ImportContext)}, or a leading {@code ", "} when
	 * injecting into an existing arg list).
	 * <p>
	 * The reachability checks guard the {@code from tensorflow import ...} named-import path: {@code TensorSpec} being in scope does not
	 * imply the signature's dtype constants (e.g. {@code float32}) are too, nor that {@code RaggedTensorSpec} is in scope for a ragged
	 * parameter ({@link InputSignature#requiredSpecTypeNames}), so emitting unconditionally would produce a {@code NameError}-raising
	 * decorator. When any required name is out of scope, emission is skipped rather than qualified—the named-import shape has no module
	 * prefix to qualify with.
	 *
	 * @param ctx The import context for the containing file.
	 * @return The {@code input_signature=...} keyword argument, or empty.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/585">Issue 585</a>
	 */
	private Optional<String> computeInputSignatureKeyword(ImportContext ctx) {
		if (!this.getInferInputSignatures())
			return Optional.empty();
		/*
		 * The signature's own spec-type names (`TensorSpec` and/or `RaggedTensorSpec`) are authoritative for reachability. A separate
		 * upfront `TensorSpec`-reachable gate would be redundant for a dense signature and would wrongly block a ragged-only signature when
		 * `RaggedTensorSpec` is imported but `TensorSpec` is not.
		 */
		return inputSignatureKeyword(this.inferInputSignature().signature(), ctx);
	}

	/**
	 * Returns the {@code input_signature=...} keyword argument for the given signature when all its names are reachable under the given
	 * import context, and {@link Optional#empty} otherwise; the emission check of {@link #computeInputSignatureKeyword(ImportContext)}.
	 *
	 * @param signature The signature to emit, if any.
	 * @param ctx The import context for the containing file.
	 * @return The {@code input_signature=...} keyword argument, or empty.
	 */
	private static Optional<String> inputSignatureKeyword(Optional<InputSignature> signature, ImportContext ctx) {
		return signature.filter(sig -> sig.requiredSpecTypeNames().stream().allMatch(ctx::nameReachable))
				.filter(sig -> sig.requiredDTypeNames().stream().allMatch(ctx::nameReachable))
				.map(sig -> "input_signature=" + sig.toTensorSpecList(ctx.prefix()));
	}

	/**
	 * Whether an inferred input signature can actually be emitted into this function's decorator under the containing file's import shape.
	 * Gates {@code RECONFIGURE} selection in {@link #check()} so a passing precondition is never reported for a no-op transformation: a
	 * file with no TensorFlow import of its own is resolved against the line {@link #injectImport(IDocument, List)} injects (issue 1018),
	 * but the named-import shape ({@code from tensorflow import function}) can leave {@code TensorSpec} or a dtype constant out of scope,
	 * in which case {@link #computeInputSignatureKeyword(ImportContext)} yields nothing and {@link #reconfigure()} would produce no edit.
	 * True implies both that a signature was inferred and that all its names are reachable, so a selected reconfiguration always rewrites
	 * the decorator.
	 *
	 * @return True iff the inferred input signature is emittable under this file's import shape.
	 */
	private boolean canEmitInferredInputSignature() {
		return this.computeInputSignatureKeyword(this.emissionImportContext()).isPresent();
	}

	/**
	 * Returns the parenthesized {@code (input_signature=[tf.TensorSpec(...)])} argument-list text, or empty if
	 * {@link #computeInputSignatureKeyword(ImportContext)}'s gate fails. Used for the fresh-decorator and argless-existing-decorator cases
	 * (the latter is a Phase 3 {@code RECONFIGURE} sub-case). Callers compose this into their surrounding text (a single {@code InsertEdit}
	 * in {@link #convertToHybrid()}) or wrap it in an {@code InsertEdit} at an AST-derived offset ({@link #reconfigure()}). For injecting
	 * into an existing non-empty argument list, use {@link #computeInputSignatureKeyword(ImportContext)} directly with a leading
	 * {@code ", "}.
	 *
	 * @param ctx The import context for the containing file.
	 * @return The parenthesized {@code (input_signature=...)} text, or empty if the gate fails.
	 */
	private Optional<String> addInputSignature(ImportContext ctx) {
		Optional<String> ret = this.computeInputSignatureKeyword(ctx).map(kw -> "(" + kw + ")");
		this.inferredSignatureEmitted |= ret.isPresent();
		return ret;
	}

	private static int getLineToInsertImport(IDocument doc) {
		PyImportsHandling handling = new PyImportsHandling(doc);
		int lastFoundImportLine = -1;

		for (Iterator<ImportHandle> it = handling.iterator(); it.hasNext();) {
			ImportHandle importHandle = it.next();
			lastFoundImportLine = importHandle.endFoundLine;
		}

		return lastFoundImportLine + 1;
	}

	private static ImportContext getImportContext(IDocument doc) {
		PyImportsHandling handling = new PyImportsHandling(doc);

		// Full pass over every import, then decide — a single `from tensorflow import function` must not short-circuit the scan and
		// miss a later `import tensorflow as tf` (or a `TensorSpec` in the same statement) that does make the signature emittable (#578).
		String qualifiedPrefix = null;
		boolean wildcard = false;
		Set<String> namedImports = new HashSet<>();

		for (ImportHandle importHandle : handling)
			for (ImportHandleInfo importHandleInfo : importHandle.getImportInfo()) {
				String fromImportStr = importHandleInfo.getFromImportStrWithoutUnwantedChars();
				boolean fromTensorflow = fromImportStr != null && fromImportStr.equals(TENSORFLOW_MODULE);

				for (String importStr : importHandleInfo.getImportedStr())
					if (importStr.equals(TENSORFLOW_MODULE))
						qualifiedPrefix = TENSORFLOW_MODULE + ".";
					else if (importStr.startsWith(TENSORFLOW_MODULE + " as"))
						qualifiedPrefix = importStr.substring((TENSORFLOW_MODULE + " as ").length(), importStr.length()) + ".";
					else if (fromTensorflow)
						if (importStr.equals("*")) // wildcard: TensorSpec and the dtype constants are reachable unqualified.
							wildcard = true;
						else
							// Every explicitly named symbol, so the gate can check `TensorSpec` and the signature's dtype constants.
							namedImports.add(importStr);
			}

		// Precedence: a qualified `import tensorflow [as X]` qualifies `function`, `TensorSpec`, and the dtype constants under one
		// prefix, so it wins over a named `from`-import that may bring only a subset into scope. A wildcard brings everything
		// unqualified. Otherwise a named `from tensorflow import ...` makes `function` reachable unqualified, and `TensorSpec` and the
		// dtype constants only if they too were named.
		if (qualifiedPrefix != null)
			return new ImportContext(qualifiedPrefix, true, Collections.emptySet());
		if (wildcard)
			return new ImportContext("", true, Collections.emptySet());
		if (namedImports.contains("function"))
			return new ImportContext("", false, namedImports);

		// not found.
		return null;
	}
}
