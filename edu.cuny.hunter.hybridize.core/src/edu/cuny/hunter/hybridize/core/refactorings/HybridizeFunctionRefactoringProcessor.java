package edu.cuny.hunter.hybridize.core.refactorings;

import static com.google.common.collect.Iterables.concat;
import static edu.cuny.hunter.hybridize.core.utils.Util.getPath;
import static edu.cuny.hunter.hybridize.core.utils.Util.getPythonPath;
import static java.lang.Boolean.TRUE;
import static org.eclipse.core.runtime.Platform.getLog;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Queue;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.eclipse.core.resources.IFile;
import org.eclipse.core.resources.IProject;
import org.eclipse.core.runtime.CoreException;
import org.eclipse.core.runtime.ILog;
import org.eclipse.core.runtime.IPath;
import org.eclipse.core.runtime.IProgressMonitor;
import org.eclipse.core.runtime.NullProgressMonitor;
import org.eclipse.core.runtime.OperationCanceledException;
import org.eclipse.core.runtime.Status;
import org.eclipse.core.runtime.SubMonitor;
import org.eclipse.jface.text.BadLocationException;
import org.eclipse.ltk.core.refactoring.Change;
import org.eclipse.ltk.core.refactoring.CompositeChange;
import org.eclipse.ltk.core.refactoring.NullChange;
import org.eclipse.ltk.core.refactoring.RefactoringStatus;
import org.eclipse.ltk.core.refactoring.RefactoringStatusEntry;
import org.eclipse.ltk.core.refactoring.TextChange;
import org.eclipse.ltk.core.refactoring.TextFileChange;
import org.eclipse.ltk.core.refactoring.participants.CheckConditionsContext;
import org.eclipse.ltk.core.refactoring.participants.RefactoringParticipant;
import org.eclipse.ltk.core.refactoring.participants.SharableParticipants;
import org.eclipse.text.edits.MalformedTreeException;
import org.eclipse.text.edits.TextEdit;
import org.python.pydev.core.preferences.InterpreterGeneralPreferences;
import org.python.pydev.parser.jython.SimpleNode;

import com.ibm.wala.cast.ipa.callgraph.CAstCallGraphUtil;
import com.ibm.wala.cast.python.ipa.callgraph.PytestEntrypointBuilder;
import com.ibm.wala.cast.python.ipa.callgraph.PytesttEntrypoint;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.loader.ScriptOutsidePythonPathException;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.client.TensorGenerator;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.ide.util.ProgressMonitorDelegate;
import com.ibm.wala.ipa.callgraph.AnalysisOptions;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.CallGraphBuilderCancelException;
import com.ibm.wala.ipa.callgraph.Entrypoint;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.modref.ModRef;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.intset.OrdinalSet;

import edu.cuny.citytech.refactoring.common.core.RefactoringProcessor;
import edu.cuny.citytech.refactoring.common.core.TimeCollector;
import edu.cuny.hunter.hybridize.core.analysis.AmbiguousDeclaringModuleException;
import edu.cuny.hunter.hybridize.core.analysis.CantComputeRecursionException;
import edu.cuny.hunter.hybridize.core.analysis.CantInferPrimitiveParametersException;
import edu.cuny.hunter.hybridize.core.analysis.CantInferTensorParametersException;
import edu.cuny.hunter.hybridize.core.analysis.DepthLimitedPoint;
import edu.cuny.hunter.hybridize.core.analysis.ExceptionHandlerAnalysis;
import edu.cuny.hunter.hybridize.core.analysis.ExportAnalysis;
import edu.cuny.hunter.hybridize.core.analysis.Function;
import edu.cuny.hunter.hybridize.core.analysis.FunctionDefinition;
import edu.cuny.hunter.hybridize.core.analysis.LostPyDevAnswerError;
import edu.cuny.hunter.hybridize.core.analysis.NoDeclaringModuleException;
import edu.cuny.hunter.hybridize.core.analysis.NoTextSelectionException;
import edu.cuny.hunter.hybridize.core.analysis.PreconditionFailure;
import edu.cuny.hunter.hybridize.core.analysis.SuppliedDefaultDeletion;
import edu.cuny.hunter.hybridize.core.analysis.UndeterminablePythonSideEffectsException;
import edu.cuny.hunter.hybridize.core.analysis.Util;
import edu.cuny.hunter.hybridize.core.descriptors.HybridizeFunctionRefactoringDescriptor;
import edu.cuny.hunter.hybridize.core.messages.Messages;
import edu.cuny.hunter.hybridize.core.wala.ml.EclipsePythonProjectTensorAnalysisEngine;
import edu.cuny.hunter.hybridize.core.wala.ml.PythonModRefWithBuiltinFunctions;

public class HybridizeFunctionRefactoringProcessor extends RefactoringProcessor {

	private static final String DUMP_CALL_GRAPH_PROPERTY_KEY = "edu.cuny.hunter.hybridize.dumpCallGraph";

	private static final String DUMP_TENSOR_ANALYSIS_PROPERTY_KEY = "edu.cuny.hunter.hybridize.dumpTensorAnalysis";

	private static final String INFER_INPUT_SIGNATURES_PROPERTY_KEY = "edu.cuny.hunter.hybridize.inferInputSignatures";

	private static final ILog LOG = getLog(HybridizeFunctionRefactoringProcessor.class);

	/**
	 * The order {@link Function}s are processed in: by project, file, and position in the file. Some analysis state is first-come, so
	 * processing in the hash order of a {@link Set} of {@link Function}s, which changes from run to run, could change what is emitted.
	 */
	public static final Comparator<Function> PROCESSING_ORDER = Comparator.comparing((Function f) -> f.getProject().getName())
			.thenComparing(f -> f.getContainingFile().getPath()).thenComparingInt(Function::getBeginningLineNumber)
			.thenComparingInt(Function::getDefinitionOrdinal).thenComparing(Function::getIdentifier);

	private Set<Function> functions = new LinkedHashSet<>();

	private Map<IProject, PythonSSAPropagationCallGraphBuilder> projectToCallGraphBuilder = new HashMap<>();

	/**
	 * The mod analysis of each project, computed at most once per project. Concurrent because functions may be checked in parallel, and
	 * {@link #computeMod(IProject, CallGraph, PointerAnalysis)} is first called from that loop.
	 */
	private Map<IProject, Map<CGNode, OrdinalSet<PointerKey>>> projectToMod = new ConcurrentHashMap<>();

	private Map<IProject, CallGraph> projectToCallGraph = new HashMap<>();

	/**
	 * Whether a script that no PYTHONPATH entry contains is left out of the analysis rather than failing its project
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/990). Off by default, since such a script means the project's
	 * source folders do not cover its code, and whether it matters is the project owner's call, not the tool's.
	 */
	private boolean skipScriptsOutsidePythonPath;

	/** Each project's scripts that were left out of the analysis because no PYTHONPATH entry contains them, relative to the project. */
	private Map<IProject, List<String>> projectToSkippedScripts = new HashMap<>();

	private Map<IProject, TensorTypeAnalysis> projectToTensorTypeAnalysis = new HashMap<>();

	/**
	 * True iff the {@link CallGraph} should be displayed.
	 */
	private boolean dumpCallGraph = Boolean.getBoolean(DUMP_CALL_GRAPH_PROPERTY_KEY);

	/**
	 * True iff the whole {@link TensorTypeAnalysis} should be logged. Its rendering grows with the call graph and passes the maximum
	 * {@link String} length on large projects, so it is off unless asked for.
	 */
	private boolean dumpTensorAnalysis = Boolean.getBoolean(DUMP_TENSOR_ANALYSIS_PROPERTY_KEY);

	private boolean alwaysCheckPythonSideEffects;

	private boolean alwaysCheckRecursion;

	private boolean alwaysCheckTensorComputation;

	private boolean alwaysCheckEagerOnlyCalls;

	private boolean alwaysCheckNumpyCalls;

	private boolean alwaysCheckStaticShapeReads;

	private boolean alwaysCheckStaleVariableReads;

	private boolean alwaysCheckTensorIteration;

	private boolean alwaysCheckKerasSymbolicArguments;

	private boolean ignoreBooleansInLiteralCheck = true;

	private boolean processFunctionsInParallel;

	/**
	 * True iff entry points corresponding to tests should be used in the {@link CallGraph} construction.
	 */
	private boolean useTestEntryPoints;

	/**
	 * True iff we should use type hints regardless of any hybridization arguments.
	 */
	private boolean alwaysFollowTypeHints;

	/**
	 * True iff we should use context to determine tensor types.
	 */
	private boolean useSpeculativeAnalysis;

	/**
	 * True iff the refactoring should emit an inferred {@code input_signature} keyword into the generated decorator. Off by default;
	 * defaults from the {@code edu.cuny.hunter.hybridize.inferInputSignatures} system property (for headless runs), is overridden by the
	 * value passed to the constructors, and is settable from the wizard via {@link #setInferInputSignatures(boolean)} (#481).
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/481">Issue 481</a>
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/563">Issue 563</a>
	 */
	private boolean inferInputSignatures = Boolean.getBoolean(INFER_INPUT_SIGNATURES_PROPERTY_KEY);

	/**
	 * The default targeted k-CFA depth: {@link PythonTensorAnalysisEngine#MODEL_FORWARD_CFA_DEPTH}, the depth at which the model-forward
	 * archetype (chained-layer calls) recovers precise per-context tensor shapes (#600). Single source for the field default below and the
	 * evaluator's property default.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/600">Issue 600</a>
	 */
	public static final int DEFAULT_TARGETED_CFA_DEPTH = PythonTensorAnalysisEngine.MODEL_FORWARD_CFA_DEPTH;

	/**
	 * The targeted k-CFA depth forwarded to the analysis engine (#600), defaulting to {@link #DEFAULT_TARGETED_CFA_DEPTH}.
	 */
	private int targetedCfaDepth = DEFAULT_TARGETED_CFA_DEPTH;

	/**
	 * Per project, the points-to results the tensor analysis abandoned at the targeted CFA depth limit (#670), rendered as
	 * {@link DepthLimitedPoint}s. Populated during {@link #checkFinalConditions}; empty for a project whose analysis stayed within the
	 * depth. See {@link #getDepthLimitedPoints()}.
	 */
	private final Map<IProject, List<DepthLimitedPoint>> depthLimitedPoints = new HashMap<>();

	public HybridizeFunctionRefactoringProcessor() {
		// Force the use of typeshed. It's an experimental feature of PyDev.
		InterpreterGeneralPreferences.FORCE_USE_TYPESHED = TRUE;

		// Have WALA dump the call graph if appropriate.
		CAstCallGraphUtil.AVOID_DUMP.set(!this.dumpCallGraph);
	}

	public HybridizeFunctionRefactoringProcessor(boolean alwaysCheckPythonSideEffects) {
		this();
		this.alwaysCheckPythonSideEffects = alwaysCheckPythonSideEffects;
	}

	public HybridizeFunctionRefactoringProcessor(boolean alwaysCheckPythonSideEffects, boolean processFunctionsInParallel) {
		this(alwaysCheckPythonSideEffects);
		this.processFunctionsInParallel = processFunctionsInParallel;
	}

	public HybridizeFunctionRefactoringProcessor(boolean alwaysCheckPythonSideEffects, boolean processFunctionsInParallel,
			boolean alwaysCheckRecusion) {
		this(alwaysCheckPythonSideEffects, processFunctionsInParallel);
		this.alwaysCheckRecursion = alwaysCheckRecusion;
	}

	public HybridizeFunctionRefactoringProcessor(boolean alwaysCheckPythonSideEffects, boolean processFunctionsInParallel,
			boolean alwaysCheckRecusion, boolean ignoreBooleansInLiteralCheck) {
		this(alwaysCheckPythonSideEffects, processFunctionsInParallel, alwaysCheckRecusion);
		this.ignoreBooleansInLiteralCheck = ignoreBooleansInLiteralCheck;
	}

	public HybridizeFunctionRefactoringProcessor(boolean alwaysCheckPythonSideEffects, boolean processFunctionsInParallel,
			boolean alwaysCheckRecusion, boolean ignoreBooleansInLiteralCheck, boolean useTestEntryPoints) {
		this(alwaysCheckPythonSideEffects, processFunctionsInParallel, alwaysCheckRecusion, ignoreBooleansInLiteralCheck);
		this.useTestEntryPoints = useTestEntryPoints;
	}

	public HybridizeFunctionRefactoringProcessor(boolean alwaysCheckPythonSideEffects, boolean processFunctionsInParallel,
			boolean alwaysCheckRecusion, boolean ignoreBooleansInLiteralCheck, boolean useTestEntryPoints, boolean alwaysFollowTypeHints) {
		this(alwaysCheckPythonSideEffects, processFunctionsInParallel, alwaysCheckRecusion, ignoreBooleansInLiteralCheck,
				useTestEntryPoints);
		this.alwaysFollowTypeHints = alwaysFollowTypeHints;
	}

	public HybridizeFunctionRefactoringProcessor(boolean alwaysCheckPythonSideEffects, boolean processFunctionsInParallel,
			boolean alwaysCheckRecusion, boolean ignoreBooleansInLiteralCheck, boolean useTestEntryPoints, boolean alwaysFollowTypeHints,
			boolean useSpeculativeAnalysis) {
		this(alwaysCheckPythonSideEffects, processFunctionsInParallel, alwaysCheckRecusion, ignoreBooleansInLiteralCheck,
				useTestEntryPoints, alwaysFollowTypeHints, useSpeculativeAnalysis, false);
	}

	public HybridizeFunctionRefactoringProcessor(boolean alwaysCheckPythonSideEffects, boolean processFunctionsInParallel,
			boolean alwaysCheckRecusion, boolean ignoreBooleansInLiteralCheck, boolean useTestEntryPoints, boolean alwaysFollowTypeHints,
			boolean useSpeculativeAnalysis, boolean inferInputSignatures) {
		this(alwaysCheckPythonSideEffects, processFunctionsInParallel, alwaysCheckRecusion, ignoreBooleansInLiteralCheck,
				useTestEntryPoints, alwaysFollowTypeHints);
		this.useSpeculativeAnalysis = useSpeculativeAnalysis;
		this.inferInputSignatures = inferInputSignatures;
	}

	public HybridizeFunctionRefactoringProcessor(Set<FunctionDefinition> functionDefinitionSet) {
		this();

		// Convert the FunctionDefs to Functions.
		if (functions != null) {
			Set<Function> functionSet = this.getFunctions();

			for (FunctionDefinition fd : functionDefinitionSet) {
				Function function = new Function(fd, this.ignoreBooleansInLiteralCheck, this.alwaysFollowTypeHints,
						this.useSpeculativeAnalysis, this.inferInputSignatures);

				// Add the Function to the Function set.
				functionSet.add(function);
			}
		}
	}

	public HybridizeFunctionRefactoringProcessor(Set<FunctionDefinition> functionDefinitionSet, boolean alwaysCheckPythonSideEffects) {
		this(functionDefinitionSet);
		this.alwaysCheckPythonSideEffects = alwaysCheckPythonSideEffects;
	}

	public HybridizeFunctionRefactoringProcessor(Set<FunctionDefinition> functionDefinitionSet, boolean alwaysCheckPythonSideEffects,
			boolean processFunctionsInParallel) {
		this(functionDefinitionSet, alwaysCheckPythonSideEffects);
		this.processFunctionsInParallel = processFunctionsInParallel;
	}

	public HybridizeFunctionRefactoringProcessor(Set<FunctionDefinition> functionDefinitionSet, boolean alwaysCheckPythonSideEffects,
			boolean processFunctionsInParallel, boolean alwaysCheckRecursion) {
		this(functionDefinitionSet, alwaysCheckPythonSideEffects, processFunctionsInParallel);
		this.alwaysCheckRecursion = alwaysCheckRecursion;
	}

	public HybridizeFunctionRefactoringProcessor(Set<FunctionDefinition> functionDefinitionSet, boolean alwaysCheckPythonSideEffects,
			boolean processFunctionsInParallel, boolean alwaysCheckRecursion, boolean useTestEntryPoints) {
		this(functionDefinitionSet, alwaysCheckPythonSideEffects, processFunctionsInParallel, alwaysCheckRecursion);
		this.useTestEntryPoints = useTestEntryPoints;
	}

	public HybridizeFunctionRefactoringProcessor(Set<FunctionDefinition> functionDefinitionSet, boolean alwaysCheckPythonSideEffects,
			boolean processFunctionsInParallel, boolean alwaysCheckRecursion, boolean useTestEntryPoints, boolean alwaysFollowTypeHints) {
		this(functionDefinitionSet, alwaysCheckPythonSideEffects, processFunctionsInParallel, alwaysCheckRecursion, useTestEntryPoints);
		this.alwaysFollowTypeHints = alwaysFollowTypeHints;
	}

	public HybridizeFunctionRefactoringProcessor(Set<FunctionDefinition> functionDefinitionSet, boolean alwaysCheckPythonSideEffects,
			boolean processFunctionsInParallel, boolean alwaysCheckRecursion, boolean useTestEntryPoints, boolean alwaysFollowTypeHints,
			boolean useSpeculativeAnalysis) {
		this(functionDefinitionSet, alwaysCheckPythonSideEffects, processFunctionsInParallel, alwaysCheckRecursion, useTestEntryPoints,
				alwaysFollowTypeHints, useSpeculativeAnalysis, false);
	}

	public HybridizeFunctionRefactoringProcessor(Set<FunctionDefinition> functionDefinitionSet, boolean alwaysCheckPythonSideEffects,
			boolean processFunctionsInParallel, boolean alwaysCheckRecursion, boolean useTestEntryPoints, boolean alwaysFollowTypeHints,
			boolean useSpeculativeAnalysis, boolean inferInputSignatures) {
		this();

		this.alwaysCheckPythonSideEffects = alwaysCheckPythonSideEffects;
		this.alwaysCheckRecursion = alwaysCheckRecursion;
		this.processFunctionsInParallel = processFunctionsInParallel;
		this.useTestEntryPoints = useTestEntryPoints;
		this.alwaysFollowTypeHints = alwaysFollowTypeHints;
		this.useSpeculativeAnalysis = useSpeculativeAnalysis;
		this.inferInputSignatures = inferInputSignatures;

		// Convert the FunctionDefs to Functions.
		if (functions != null) {
			Set<Function> functionSet = this.getFunctions();

			for (FunctionDefinition fd : functionDefinitionSet) {
				Function function = new Function(fd, this.ignoreBooleansInLiteralCheck, this.alwaysFollowTypeHints,
						this.useSpeculativeAnalysis, this.inferInputSignatures);

				// Add the Function to the Function set.
				functionSet.add(function);
			}
		}

	}

	/**
	 * {@inheritDoc}
	 * <p>
	 * A PyDev lookup that lost its answer to a dead PyDev completion server stops the check: the returned status then has a fatal error
	 * naming the lookup, whose data is the {@link LostPyDevAnswerError} (issue 1121).
	 */
	@Override
	public RefactoringStatus checkFinalConditions(IProgressMonitor pm, CheckConditionsContext context)
			throws CoreException, OperationCanceledException {
		RefactoringStatus status = new RefactoringStatus();
		SubMonitor progress = SubMonitor.convert(pm, Messages.CheckingPreconditions, 100);
		// TODO: Adjust amount of work later.

		try {
			status.merge(this.checkFunctions(progress.split(1)));
		} catch (LostPyDevAnswerError e) {
			LOG.error(e.getMessage(), e);
			status.addEntry(RefactoringStatus.FATAL, e.getMessage(), null, Function.PLUGIN_ID, RefactoringStatusEntry.NO_CODE, e);
		}

		return status;
	}

	private RefactoringStatus checkFunctions(IProgressMonitor monitor) throws OperationCanceledException, CoreException {
		RefactoringStatus status = new RefactoringStatus();
		SubMonitor subMonitor = SubMonitor.convert(monitor, Messages.Analyzing, IProgressMonitor.UNKNOWN);
		TimeCollector timeCollector = this.getExcludedTimeCollector();

		Set<Function> allFunctions = this.getFunctions();

		// collect the projects to be analyzed.
		Map<IProject, Set<Function>> projectToFunctions = allFunctions.stream().filter(f -> f.getStatus().isOK()).sorted(PROCESSING_ORDER)
				.collect(Collectors.groupingBy(Function::getProject, LinkedHashMap::new, Collectors.toCollection(LinkedHashSet::new)));

		// process each project.
		subMonitor.beginTask("Processing projects ...", projectToFunctions.keySet().size());

		for (IProject project : projectToFunctions.keySet()) {
			// get the PYTHONPATH.
			List<File> pythonPath = getPythonPath(project);
			LOG.info("PYTHONPATH for " + project + " is: " + pythonPath + ".");
			assert pythonPath.stream().allMatch(File::exists) : "PYTHONPATH should exist.";

			// create the analysis engine for the project, and its call graph builder. A script that no PYTHONPATH entry contains fails the
			// project, naming the script, unless such scripts are to be skipped; then the engine is rebuilt without it (issue 990).
			List<IPath> skipped = new ArrayList<>();
			EclipsePythonProjectTensorAnalysisEngine candidate;
			PythonSSAPropagationCallGraphBuilder built;

			while (true) {
				candidate = new EclipsePythonProjectTensorAnalysisEngine(project, pythonPath, this.getTargetedCfaDepth(), skipped);

				try {
					built = computeCallGraphBuilder(candidate);
					break;
				} catch (IOException e) {
					throw new CoreException(Status.error("Could not compute call graph builder for: " + project.getName(), e));
				} catch (ScriptOutsidePythonPathException e) {
					IPath script = projectRelative(project, e.getScript());
					String message = "Project " + project.getName() + " has a script, " + (script == null ? e.getScript() : script)
							+ ", that none of its PYTHONPATH entries " + e.getPythonPath()
							+ " contains: its source folders do not cover it.";

					if (!this.getSkipScriptsOutsidePythonPath() || script == null || skipped.contains(script))
						throw new CoreException(
								Status.error(message + " Correct the project's source folders"
										+ (this.getSkipScriptsOutsidePythonPath() ? ""
												: ", or, in the evaluator, skip such scripts with --skip-scripts-outside-python-path")
										+ ".", e));

					LOG.warn(message + " Skipping it, as configured.");
					status.addWarning(message + " It was skipped, as configured.");
					skipped.add(script);
				}
			}

			if (!skipped.isEmpty())
				this.getProjectToSkippedScripts().put(project, skipped.stream().map(IPath::toString).toList());

			EclipsePythonProjectTensorAnalysisEngine engine = candidate;
			PythonSSAPropagationCallGraphBuilder builder = built;

			subMonitor.subTask("Building call graph.");
			CallGraph callGraph;
			try {
				callGraph = computeCallGraph(project, builder, subMonitor.split(IProgressMonitor.UNKNOWN, SubMonitor.SUPPRESS_NONE));
			} catch (CallGraphBuilderCancelException e) {
				throw new CoreException(Status.error("Could not build call graph for: " + project.getName(), e));
			}

			timeCollector.start();
			if (this.getDumpCallGraph()) {
				CAstCallGraphUtil.dumpCG(builder.getCFAContextInterpreter(), builder.getPointerAnalysis(), callGraph);
				// DotUtil.dotify(callGraph, null, PDFTypeHierarchy.DOT_FILE, "callgraph.pdf", "dot");
			}
			timeCollector.stop();

			TensorTypeAnalysis analysis;
			try {
				analysis = computeTensorTypeAnalysis(engine, builder);
			} catch (CancelException e) {
				throw new CoreException(Status.error("Could not analyze tensors for: " + project.getName(), e));
			}

			if (this.dumpTensorAnalysis)
				LOG.info("Tensor analysis: " + analysis.toString());

			// The points-to results the tensor analysis abandoned at the targeted CFA depth limit (#670), rendered WALA-free for
			// consumers outside this bundle. A non-empty population means raising this project's `targetedCfaDepth` may recover
			// precision.
			List<DepthLimitedPoint> depthLimited = engine.getDepthLimitedResults().stream()
					.map(r -> new DepthLimitedPoint(r.node().getMethod().getDeclaringClass().getName().toString(), r.valueNumber(),
							r.callStringLength()))
					.toList();
			this.depthLimitedPoints.put(project, depthLimited);

			if (!depthLimited.isEmpty())
				LOG.warn("Tensor analysis for " + project.getName() + " abandoned " + depthLimited.size() + " points-to result"
						+ (depthLimited.size() > 1 ? "s" : "") + " at the targeted CFA depth limit (currently " + this.getTargetedCfaDepth()
						+ "); raising targetedCfaDepth may recover precision.");

			// The tensor-typed pointer keys mapped to their producing-library origins, computed once and shared across this project's
			// functions (issue 709, wala/ML#724).
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys = Util.computeTensorTypedOrigins(analysis);

			subMonitor.checkCanceled();

			Set<Function> projectFunctions = projectToFunctions.get(project);

			// The program's exported interfaces (SavedModels and TensorFlow Lite conversions), computed at most once per project and shared
			// across its functions, and only when some function has a supplied input signature that the adjudication could narrow (issue
			// 808) or is hybrid without one, and so may be a SavedModel signature (issue 1352). Built on first use rather than up front,
			// since whether a function qualifies is known only once it has been analyzed.
			AtomicReference<ExportAnalysis> exportAnalysis = new AtomicReference<>();

			// analyze Python functions.
			LOG.info("Analyzing " + projectFunctions.size() + " function" + (allFunctions.size() > 1 ? "s" : "") + ".");
			subMonitor.beginTask(Messages.AnalyzingFunctions, projectFunctions.size());

			// check preconditions.
			LOG.info("Checking " + projectFunctions.size() + " function" + (allFunctions.size() > 1 ? "s" : "") + ".");
			subMonitor.beginTask(Messages.CheckingFunctions, allFunctions.size());

			// Hybridization state for every function first: the caller-coverage advisory (issue 767) is a whole-set property,
			// consulted while checking each individual function, so its base facts must exist before any check runs.
			this.getStream(projectFunctions).forEach(func -> {
				LOG.info("Discovering if " + func + " is hybrid.");
				func.computeHybridization(this.splitForFunction(subMonitor));
			});

			// Which functions have every known call path dominated by a hybridized caller (issue 767, phase 1): an advisory and a
			// measurement column, never a decision.
			Set<Function> callerCovered = Function.computeCallerCoverage(projectFunctions, callGraph);
			projectFunctions.forEach(func -> func.setCallerCovered(callerCovered.contains(func)));

			// Whether each function passes an invalid name argument to a TensorFlow API (issues 814 and 1087), and then which call
			// one whose name argument raises under tracing. The scan is purely syntactic—no call-graph prerequisite and negligible
			// cost—so it runs unconditionally rather than sharing the gate, and before any check, since a caller's verdict reads its
			// callees'.
			projectFunctions.forEach(Function::computeInvalidNameArguments);
			Function.computeInvalidNameArgumentCallers(projectFunctions, callGraph);

			// The modules whose `try` statements are read for the `except` clauses around a call (issue 1014): those of the project's
			// functions, by the absolute path of their file, each read once and shared across the functions.
			Map<String, ExceptionHandlerAnalysis> modules = new HashMap<>();

			// The same modules with their files and documents, where a call supplying a parameter its default may be edited (#1323).
			Map<String, SuppliedDefaultDeletion.SourceModule> sourceModules = new HashMap<>();

			for (Function func : projectFunctions) {
				SimpleNode module = func.getContainingModule();

				if (module != null) {
					modules.computeIfAbsent(func.getContainingFile().getAbsolutePath(), k -> new ExceptionHandlerAnalysis(module));
					sourceModules.computeIfAbsent(func.getContainingFile().getAbsolutePath(),
							k -> new SuppliedDefaultDeletion.SourceModule(func.getContainingActualFile(), func.getContainingDocument(),
									module));
				}
			}

			this.getStream(projectFunctions).forEach(func -> {
				LOG.info("Checking function: " + func + ".");

				// Which of the function's nodes are reached only from call sites the tests declare must fail (issue 888), and, for an
				// eager function, which are reached only from guarded call sites (issue 1014). Must precede tensor-parameter inference,
				// which is where the per-node evidence is read and attributed. Exits immediately for a hybrid function unless signature
				// inference is on, the only consumer of the exclusion.
				func.computeExpectedFailureNodes(callGraph, builder.getPointerAnalysis(), modules);

				try {
					func.inferTensorParameters(analysis, callGraph, builder, this.splitForFunction(subMonitor));
				} catch (CantInferTensorParametersException e) {
					LOG.warn("Unable to compute whether " + func + " has tensor parameters.", e);
					func.addFailure(PreconditionFailure.UNDETERMINABLE_TENSOR_PARAMETER,
							"Can't infer tensor parameters for this function.");
				} catch (Exception e) {
					throw new RuntimeException("Could not infer tensor parameters for: " + func + ".", e);
				}

				// Which defaulted parameters no caller supplies, and so may be left out of an inferred input signature (#787). Cheap
				// enough to run unconditionally: it exits immediately for a function with no defaulted parameter, and
				// `computeInputSignature` reads only the cache it populates.
				// Whether the function's class extends a Keras layer or model as the engine models it is the other half of that question:
				// Keras itself supplies `training` and `mask` to such a class's `call` (issue 1099). Also cheap: a walk over the class's
				// bases, with no points-to query.
				try {
					func.inferSuppliedParameters(callGraph, sourceModules, this.splitForFunction(subMonitor));
					func.computeExtendsKerasCallableClass(callGraph);
					// Whether a keyword can reach a `**kwargs` parameter, which an input signature would make raise (#1397). After the
					// Keras check, since Keras passes `training` to a layer's `call` itself.
					func.inferKeywordReachingVariableKeywordParameter(callGraph);
				} catch (CoreException e) {
					LOG.error("Can't infer supplied parameters for: " + func + ".", e);
					throw new RuntimeException("Can't infer supplied parameters for: " + func + ".", e);
				}

				try {
					func.inferPrimitiveParameters(callGraph, builder.getPointerAnalysis(), this.splitForFunction(subMonitor));
				} catch (CantInferPrimitiveParametersException e) {
					LOG.warn("Unable to infer primitive parameters for: " + func + ".", e);
					func.addFailure(PreconditionFailure.UNDETERMINABLE_PRIMITIVE_PARAMETER,
							"Can't infer primitive parameters for this function.");
				} catch (CoreException e) {
					LOG.error("Can't infer primitive parameters.", e);
					throw new RuntimeException("Can't infer primitive parameters.", e);
				}

				// Check Python side-effects.
				try {
					if (this.getAlwaysCheckPythonSideEffects() || func.isHybrid()
							|| func.getHasTensorParameter() != null && func.getHasTensorParameter()) {
						Map<CGNode, OrdinalSet<PointerKey>> mod = this.computeMod(project, callGraph, builder.getPointerAnalysis());
						func.inferPythonSideEffects(mod, callGraph, builder.getPointerAnalysis());
					}
				} catch (UndeterminablePythonSideEffectsException e) {
					LOG.warn("Unable to infer side-effects of: " + func + ".", e);
					func.addFailure(PreconditionFailure.UNDETERMINABLE_SIDE_EFFECTS,
							"Can't infer side-effects, most likely due to a call graph issue caused by a decorator or a missing function call.");
				} catch (CoreException e) {
					LOG.error("Can't determine side-effects.", e);
					throw new RuntimeException("Can't determine side-effects.", e);
				}

				// Whether a hybrid function is exported as a SavedModel serving signature, which TensorFlow builds only from a
				// tf.function, so that no hybrid-to-eager rule removes its decorator (issue 1352). A supplied input signature already
				// keeps the function hybrid, so only a hybrid function without one is checked. Such a function is a candidate for an
				// inferred input signature even with no tensor parameter, so under inference what its parameters receive as Python
				// scalars is read too, and whether it is recursive below, since an added signature requires that it is not.
				if (TRUE.equals(func.isHybrid()) && !func.getHybridizationParameters().hasInputSignatureParam())
					func.computeSavedModelSignature(getExportAnalysis(exportAnalysis, callGraph, builder.getPointerAnalysis()));

				boolean savedModelSignatureInference = func.getInferInputSignatures() && TRUE.equals(func.getSavedModelSignature());

				if (savedModelSignatureInference)
					func.computeScalarDTypes(callGraph, builder);

				// Whether each required parameter not classified as a tensor receives only values convertible to tensors, which decides
				// whether the function is an input-signature candidate (issue 1400). Only a function that is hybrid, or has a tensor
				// parameter and so may be converted, can be one.
				if ((TRUE.equals(func.isHybrid()) || TRUE.equals(func.getHasTensorParameter())) && func.hasRequiredNonTensorParameter())
					func.computeConvertibleParameters(callGraph, builder);

				// Check recursion.
				try {
					// NOTE: Whether a hybrid function is recursive is irrelevant; if the function has no tensor parameter, de-hybridizing
					// it does not violate semantics preservation as potential retracing happens regardless. We do, however, issue a
					// refactoring warning when a hybrid function with a tensor parameter is recursive.
					if (this.getAlwaysCheckRecursion() || func.getHasTensorParameter() != null && func.getHasTensorParameter()
							|| savedModelSignatureInference)
						func.computeRecursion(callGraph);
				} catch (CantComputeRecursionException e) {
					LOG.warn("Unable to compute whether " + func + " is recursive.", e);
					func.addFailure(PreconditionFailure.CANT_APPROXIMATE_RECURSION, "Can't compute whether this function is recursive.");
				} catch (CoreException e) {
					LOG.error("Can't compute recursion.", e);
					throw new RuntimeException("Can't compute recursion.", e);
				}

				// Check whether the function performs a tensor computation (issue 709). The result affects a decision only for a
				// tensor-parameter candidate with no primitive parameter—eager (barren blocks hybridization) or hybrid (barren
				// de-hybridizes); a function with a primitive parameter fails or de-hybridizes on the literal regardless, so computing it
				// there is wasted. This gate is deliberately narrower than the recursion check, whose result is consulted for every
				// tensor-parameter candidate. Overridable to run on every function via alwaysCheckTensorComputation. It decides a hybrid
				// function that takes no arguments too, since that function computes on captured tensors, not parameters (issue 1329).
				boolean tensorParameter = func.getHasTensorParameter() != null && func.getHasTensorParameter();
				boolean noPrimitiveParameter = func.getHasPrimitiveParameter() != null && !func.getHasPrimitiveParameter();
				boolean barrenCouldDecide = tensorParameter && noPrimitiveParameter
						|| TRUE.equals(func.isHybrid()) && func.takesNoArguments();

				if (this.getAlwaysCheckTensorComputation() || barrenCouldDecide)
					func.computeTensorComputation(callGraph, builder.getPointerAnalysis(), tensorTypedKeys);

				// A supplied input signature that disagrees with its reachable calls is reported per parameter, and a dtype disagreement
				// behaves differently by the kind of argument the calls pass (issue 808). Only a modeled supplied signature, compared under
				// inference, can disagree, so the kinds are computed only there.
				if (hasAdjudicableSignature(func)) {
					func.computeArgumentKinds(callGraph, builder.getPointerAnalysis(), tensorTypedKeys);
					func.computeExported(getExportAnalysis(exportAnalysis, callGraph, builder.getPointerAnalysis()));
				}

				// Check whether the function calls an eager-only API (issue 363). Its failure is reachable in exactly the same
				// precondition region as the barren check, so it shares the gate; overridable independently via
				// alwaysCheckEagerOnlyCalls.
				if (this.getAlwaysCheckEagerOnlyCalls() || barrenCouldDecide)
					func.computeEagerOnlyCalls(callGraph, builder.getPointerAnalysis(), tensorTypedKeys);

				// Check whether the function applies numpy to parameter-flowing values (issue 740). Same reachable region, same
				// gate; overridable independently via alwaysCheckNumpyCalls.
				if (this.getAlwaysCheckNumpyCalls() || barrenCouldDecide)
					func.computeNumpyCallsOnParameters(callGraph, builder.getPointerAnalysis(), analysis);

				// Check whether the inferred input signature leaves unresolved an axis the body reads statically (issue 811). Same
				// reachable region, same gate; overridable independently via alwaysCheckStaticShapeReads. The compute short-circuits
				// Collect the eager-effective dtypes each parameter's direct consumers impose (issue 861, Case 1): a singleton
				// divergence pins the emitted spec's dtype, a plural set declines. Must precede any signature materialization
				// (the static-shape-read check below triggers the memoized inference), or the pin misses the emitted spec.
				if (barrenCouldDecide)
					func.computeEagerDtypeCoercions(callGraph, analysis, builder.getPointerAnalysis());

				// Check whether an element of a NumPy argument is combined with a value of another dtype (issue 1111). Same reachable
				// region and gate; a caller-side origin query per parameter, and a body scan only for a parameter passed an array.
				if (barrenCouldDecide)
					func.computeNumpyElementDtypeCoercions(callGraph, analysis, builder.getPointerAnalysis(), tensorTypedKeys);

				// Check whether a caller receives a NumPy array from the function (issue 1199). Same reachable region and gate; one
				// origin lookup per call site's result.
				if (barrenCouldDecide)
					func.computeReturnsNumpyArray(callGraph, builder.getPointerAnalysis(), tensorTypedKeys);

				// to a determinate pass when no signature would be emitted.
				if (this.getAlwaysCheckStaticShapeReads() || barrenCouldDecide)
					func.computeUnresolvedStaticallyReadAxes(callGraph, builder);

				// Whether the replica dispatch is a caller decides if an emitted signature would describe a calling convention
				// the function is never called by (issue 928). Cheap: a caller-direction walk with no points-to query.
				func.computeReplicaInvoked(callGraph);

				// Check whether the function snapshots a model's variables before the model's first call (issue 822). Same
				// reachable region, same gate; overridable independently via alwaysCheckStaleVariableReads.
				if (this.getAlwaysCheckStaleVariableReads() || barrenCouldDecide)
					func.computeStaleVariableReads(callGraph, builder.getPointerAnalysis());

				// Check whether the function iterates a parameter-derived tensor (issue 830), assigns into one (issue 1098), passes one
				// to tf.constant (issue 1169), or reads after a loop over a tensor a list the loop appends to (issue 1350). Same
				// reachable region, same gate; overridable independently via alwaysCheckTensorIteration.
				if (this.getAlwaysCheckTensorIteration() || barrenCouldDecide)
					func.computeTensorParameterIteration(callGraph, builder, analysis, tensorTypedKeys);

				// Check whether a call site passes a Keras symbolic tensor (issue 887). Same reachable region, same gate;
				// overridable independently via alwaysCheckKerasSymbolicArguments.
				if (this.getAlwaysCheckKerasSymbolicArguments() || barrenCouldDecide)
					func.computeKerasSymbolicArguments(callGraph, builder.getPointerAnalysis(), tensorTypedKeys);

				// Check whether a returned or passed value does not cross the tf.function boundary as written (issue 1075), and whether
				// a returned value may be a Python primitive whose result a caller uses (issue 1117) or a tf.TensorShape (issue 1293).
				// Same reachable region and gate; a points-to query per return and per caller argument, and a use query per caller
				// result.
				if (barrenCouldDecide)
					func.computeUncrossableBoundaryValues(callGraph, builder);

				// A hybrid function a caller passes a set raises on every such call, which no conversion of it would preserve, so it is
				// only warned about (issue 1184).
				if (TRUE.equals(func.isHybrid()))
					func.checkSetArguments(callGraph, builder);

				// Check whether a shape known only as a tensor value crosses the boundary, inbound or outbound, which tracing loses. Same
				// reachable region and gate; a def-use walk over the function and the user functions it calls.
				if (barrenCouldDecide)
					func.computeShapeValueAcrossBoundary(callGraph, builder, tensorTypedKeys);

				// Check whether the function reshapes with a shape that may be a scalar, which graph shape inference rejects (issue 1170).
				// Same reachable region and gate; a transitive walk asking the engine which APIs each call invokes and the rank of a
				// reshape's shape operand.
				if (barrenCouldDecide)
					func.computeReshapesWithScalarShape(callGraph, builder, analysis);

				// Check whether a hybrid function calls an API that works only while a graph is being built, which removing its decorator
				// breaks (issue 1171). Only a hybrid function can be de-hybridized, so only it is checked; a transitive walk asking the
				// engine which APIs each call invokes.
				if (TRUE.equals(func.isHybrid()))
					func.computeGraphOnlyCalls(callGraph, builder);

				// Check whether the function may build a Keras layer, whose variables a trace would create outside the enclosing layers'
				// name scopes (issue 1172). Same reachable region and gate; a transitive walk, through library nodes too, asking the
				// engine which APIs each call invokes.
				if (barrenCouldDecide)
					func.computeMayBuildLayers(callGraph, builder, tensorTypedKeys);

				// Check whether the function reads a tensor or a Python scalar from a field another function rebinds (issues 1076 and
				// 1048). Same reachable region and gate; a ref query per instruction of the reader's closure and a memoized mod query per
				// writer.
				if (barrenCouldDecide)
					func.computeReboundStateReads(callGraph, builder.getPointerAnalysis(), tensorTypedKeys);

				// check the function preconditions.
				func.check();

				if (!this.getProcessFunctionsInParallel())
					subMonitor.worked(1);

				assert func.hasOnlyOneFailurePerKind() : "Count failures only once.";
			});

			// Once each function's preconditions decide whether its decorator carries the signature its deletions accompany (#1323).
			projectFunctions.forEach(Function::reportSuppliedDefaultDeletions);

			// Merged after the loop rather than inside it: a RefactoringStatus isn't thread-safe, and this keeps the entries in the
			// functions' order however they were checked (issue 315).
			projectFunctions.forEach(func -> status.merge(func.getStatus()));

			if (this.getProcessFunctionsInParallel())
				subMonitor.worked(projectFunctions.size());
		}

		return status;
	}

	/**
	 * Returns a progress monitor for one step of one function's analysis. A {@link SubMonitor} isn't thread-safe and supports one active
	 * child at a time, so when functions are processed in parallel, each step gets a monitor that reports no progress, which is reported
	 * after the loop instead, but still answers whether the loop's monitor was canceled (issue 315).
	 *
	 * @param monitor The monitor of the loop over the functions.
	 * @return A child of the given monitor, or, when functions are processed in parallel, a monitor reporting only its cancellation.
	 * @throws OperationCanceledException If the loop's monitor was canceled.
	 */
	private IProgressMonitor splitForFunction(SubMonitor monitor) {
		if (!this.getProcessFunctionsInParallel())
			return monitor.split(IProgressMonitor.UNKNOWN);

		monitor.checkCanceled();

		return new NullProgressMonitor() {
			@Override
			public boolean isCanceled() {
				return monitor.isCanceled();
			}
		};
	}

	/**
	 * Returns the project's export analysis, scanning the program for it on first use.
	 *
	 * @param exportAnalysis The project's export analysis, empty until first use.
	 * @param callGraph The call graph.
	 * @param pointerAnalysis The pointer analysis.
	 * @return The project's export analysis.
	 */
	private static ExportAnalysis getExportAnalysis(AtomicReference<ExportAnalysis> exportAnalysis, CallGraph callGraph,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		// Locked rather than updated atomically, since a lost race would repeat the whole-program scan.
		synchronized (exportAnalysis) {
			ExportAnalysis exports = exportAnalysis.get();

			if (exports == null) {
				exports = new ExportAnalysis(callGraph, pointerAnalysis);
				exportAnalysis.set(exports);
			}

			return exports;
		}
	}

	private Map<CGNode, OrdinalSet<PointerKey>> computeMod(IProject project, CallGraph callGraph,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		// Atomic, so parallel function checks compute the whole-program closure once rather than each racing to compute it.
		return this.getProjectToMod().computeIfAbsent(project, p -> {
			ModRef<InstanceKey> modRef = new PythonModRefWithBuiltinFunctions();
			return modRef.computeMod(callGraph, pointerAnalysis);
		});
	}

	/**
	 * Whether the function has a supplied input signature that the adjudication compares with the inferred one (issue 808): it is hybrid,
	 * inference is on, and the supplied signature is modeled.
	 *
	 * @param func The function.
	 * @return True iff the function's supplied signature is adjudicated.
	 */
	private static boolean hasAdjudicableSignature(Function func) {
		return Boolean.TRUE.equals(func.isHybrid()) && func.getInferInputSignatures() && func.getHybridizationParameters() != null
				&& func.getHybridizationParameters().getSuppliedInputSignature().isPresent();
	}

	/**
	 * Returns a {@link Stream} of {@link Function}s. Properties of the stream are dependent on the state of this
	 * {@link HybridizeFunctionRefactoringProcessor}.
	 *
	 * @param functions The {@link Set} of {@link Function}s from which to derive a {@link Stream}.
	 * @return A potentially parallel {@link Stream} of {@link Function}s.
	 */
	private Stream<Function> getStream(Set<Function> functions) {
		Stream<Function> stream = functions.stream();
		return this.getProcessFunctionsInParallel() ? stream.parallel() : stream;
	}

	private TensorTypeAnalysis computeTensorTypeAnalysis(EclipsePythonProjectTensorAnalysisEngine engine,
			PythonSSAPropagationCallGraphBuilder builder) throws CancelException {
		Map<IProject, TensorTypeAnalysis> projectToTensorTypeAnalysis = this.getProjectToTensorTypeAnalysis();
		IProject project = engine.getProject();

		if (!projectToTensorTypeAnalysis.containsKey(project)) {
			TensorTypeAnalysis analysis = engine.performAnalysis(builder);
			projectToTensorTypeAnalysis.put(project, analysis);

			// Surface tensor-analysis errors that the engine accumulated. Without this,
			// `getErrors()` was being silently discarded; downstream refactoring decisions
			// could be made on a partially-degraded analysis without the user knowing why.
			// `AnalysisError` (`com.ibm.wala.cast.lsp.AnalysisError`) is not exported as
			// API from Ariadne's OSGi bundle, so we erase the value type and rely on each
			// entry's `toString` for the diagnostic message.
			// Tracked in https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/401.
			Map<?, ?> errors = engine.getErrors();
			if (!errors.isEmpty()) {
				StringBuilder summary = new StringBuilder(
						"Tensor analysis encountered " + errors.size() + " error(s) for " + project + ":");
				errors.forEach((k, v) -> summary.append("\n  Pointer key ").append(k).append(": ").append(v).append("."));
				LOG.warn(summary.toString());
			}
		}

		return projectToTensorTypeAnalysis.get(project);
	}

	private CallGraph computeCallGraph(IProject project, PythonSSAPropagationCallGraphBuilder builder, IProgressMonitor monitor)
			throws CallGraphBuilderCancelException {
		Map<IProject, CallGraph> projectToCallGraph = this.getProjectToCallGraph();

		if (!projectToCallGraph.containsKey(project)) {
			ProgressMonitorDelegate monitorDelegate = ProgressMonitorDelegate.createProgressMonitorDelegate(monitor);
			AnalysisOptions options = builder.getOptions();

			if (this.getUseTestEntryPoints()) {
				// Get the current entrypoints.
				Iterable<? extends Entrypoint> defaultEntrypoints = builder.getOptions().getEntrypoints();

				// Get the pytest entrypoints.
				Iterable<Entrypoint> pytestEntrypoints = new PytestEntrypointBuilder().createEntrypoints(builder.getClassHierarchy());

				// Add the pytest entrypoints.
				Iterable<Entrypoint> entrypoints = concat(defaultEntrypoints, pytestEntrypoints);

				// Set the new entrypoints.
				builder.getOptions().setEntrypoints(entrypoints);

				for (Entrypoint ep : builder.getOptions().getEntrypoints())
					if (ep instanceof PytesttEntrypoint)
						LOG.info("Using test entrypoint: " + ep.getMethod().getDeclaringClass().getName() + ".");
					else
						LOG.info("Using entrypoint: " + ep.getMethod().getDeclaringClass().getName() + ".");
			}

			CallGraph callGraph = builder.makeCallGraph(options, monitorDelegate);
			projectToCallGraph.put(project, callGraph);
		}

		return projectToCallGraph.get(project);
	}

	private PythonSSAPropagationCallGraphBuilder computeCallGraphBuilder(EclipsePythonProjectTensorAnalysisEngine engine)
			throws IOException {
		Map<IProject, PythonSSAPropagationCallGraphBuilder> projectToCallGraphBuilder = this.getProjectToCallGraphBuilder();
		IProject project = engine.getProject();

		if (!projectToCallGraphBuilder.containsKey(project)) {
			PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
			projectToCallGraphBuilder.put(project, builder);
		}

		return projectToCallGraphBuilder.get(project);
	}

	/**
	 * Clears this processor's per-project analysis caches and the static function caches.
	 * <p>
	 * It also releases the engine's per-builder tensor caches for every builder this processor holds. The engine clears them itself at the
	 * end of its own analysis, but queries made afterward through the builder, such as the dataset-component lookups made while inferring
	 * parameters, write fresh entries that nothing else removes. Those entries' values strongly reach their weakly held builder, so they
	 * never expire on their own and would keep each builder, its call graph, and its class hierarchy alive.
	 * {@link TensorGenerator#clearCaches} is the engine's API for releasing them deterministically and is safe to call more than once.
	 */
	@Override
	public void clearCaches() {
		// Release the engine's caches before forgetting the builders that key them.
		this.getProjectToCallGraphBuilder().values().forEach(TensorGenerator::clearCaches);
		this.getProjectToCallGraphBuilder().clear();
		this.getProjectToMod().clear();
		this.getProjectToCallGraph().clear();
		this.getProjectToTensorTypeAnalysis().clear();
		this.getProjectToSkippedScripts().clear();
		Function.clearCaches();
	}

	@Override
	public Change createChange(IProgressMonitor pm) throws CoreException, OperationCanceledException {
		Set<Function> optimizableFunctions = this.getOptimizableFunctions();

		if (optimizableFunctions.isEmpty())
			return new NullChange(Messages.NoFunctionsToOptimize);

		// Pre-compute, per file, the union of dtype constants needed across all functions being converted to hybrid, so an auto-injected
		// import line covers every function's signature rather than only the first-processed one's (#588).
		Function.planAutoInjectedImports(optimizableFunctions);

		Map<IFile, Queue<TextEdit>> fileToEdits = new HashMap<>();

		// for each optimizable function (i.e., those with transformations.
		for (Function function : optimizableFunctions) {
			// get the containing file.
			IFile file = function.getContainingActualFile();

			// get the edits for that file.
			Queue<TextEdit> fileEdits = fileToEdits.get(file);

			// if we don't have one yet.
			if (fileEdits == null) {
				// create a new one.
				fileEdits = new PriorityQueue<>((x, y) -> x.getExclusiveEnd() - y.getExclusiveEnd());

				// store it in the map.
				fileToEdits.put(file, fileEdits);
			}

			// transform the function.
			List<TextEdit> funcEdits;
			try {
				funcEdits = function.transform();
			} catch (BadLocationException | MalformedTreeException | NoTextSelectionException | AmbiguousDeclaringModuleException
					| NoDeclaringModuleException e) {
				throw new CoreException(Status.error("Can't create change.", e));
			}

			// add the edit to the edits for the document.
			fileEdits.addAll(funcEdits);

			// The supplied default arguments the function's signature needs deleted, wherever their calls are (#1323).
			for (SuppliedDefaultDeletion.Deletion deletion : function.getEmittedSuppliedDefaultDeletions())
				fileToEdits.computeIfAbsent(deletion.file(), k -> new PriorityQueue<>((x, y) -> x.getExclusiveEnd() - y.getExclusiveEnd()))
						.add(deletion.toEdit());
		}

		CompositeChange ret = new CompositeChange("Hybridize");

		for (IFile file : fileToEdits.keySet()) {
			Queue<TextEdit> edits = fileToEdits.get(file);

			if (!edits.isEmpty()) {
				TextChange change = new TextFileChange(Messages.Name, file);
				change.setKeepPreviewEdits(true);
				change.setTextType("py");

				TextEdit rootEdit = edits.remove();
				change.setEdit(rootEdit);

				while (!edits.isEmpty()) {
					TextEdit edit = edits.remove();
					change.addEdit(edit);
				}

				ret.add(change);
			}
		}

		return ret;
	}

	@Override
	public Object[] getElements() {
		// TODO Auto-generated method stub
		return null;
	}

	public Set<Function> getFunctions() {
		return this.functions;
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

	/**
	 * Sets whether the refactoring should emit an inferred {@code input_signature} keyword into the generated decorator (#481).
	 *
	 * @param inferInputSignatures True iff the refactoring should emit an inferred {@code input_signature}.
	 */
	public void setInferInputSignatures(boolean inferInputSignatures) {
		this.inferInputSignatures = inferInputSignatures;
	}

	/**
	 * The targeted k-CFA depth forwarded to the analysis engine (#600).
	 *
	 * @return The targeted k-CFA depth.
	 */
	public int getTargetedCfaDepth() {
		return this.targetedCfaDepth;
	}

	/**
	 * Sets the targeted k-CFA depth forwarded to the analysis engine (#600).
	 *
	 * @param targetedCfaDepth The targeted k-CFA depth.
	 */
	public void setTargetedCfaDepth(int targetedCfaDepth) {
		this.targetedCfaDepth = targetedCfaDepth;
	}

	/**
	 * Per project, the points-to results the tensor analysis abandoned at the targeted CFA depth limit (#670). A non-empty population means
	 * raising that project's {@code targetedCfaDepth} may recover precision. Empty before {@link #checkFinalConditions} runs.
	 *
	 * @return The per-project depth-limited points, unmodifiable.
	 */
	public Map<IProject, List<DepthLimitedPoint>> getDepthLimitedPoints() {
		return Collections.unmodifiableMap(this.depthLimitedPoints);
	}

	public Set<Function> getOptimizableFunctions() {
		return this.getFunctions().parallelStream().filter(f -> !f.getStatus().hasError()).sorted(PROCESSING_ORDER)
				.collect(Collectors.toCollection(LinkedHashSet::new));
	}

	@Override
	public String getIdentifier() {
		return HybridizeFunctionRefactoringDescriptor.REFACTORING_ID;
	}

	@Override
	public String getProcessorName() {
		return Messages.Name;
	}

	private boolean getAlwaysCheckPythonSideEffects() {
		return this.alwaysCheckPythonSideEffects;
	}

	public boolean getAlwaysCheckRecursion() {
		return alwaysCheckRecursion;
	}

	public boolean getAlwaysCheckTensorComputation() {
		return this.alwaysCheckTensorComputation;
	}

	/**
	 * Force the tensor-computation check (issue 709) on every candidate, not only tensor-parameter ones. Off by default: the check only
	 * affects a transformation decision when the function has a tensor parameter, so this is for measurement (reporting barren-ness
	 * corpus-wide) and to hedge against a missed tensor parameter, mirroring the {@code alwaysCheckRecursion} and side-effect flags.
	 *
	 * @param alwaysCheckTensorComputation Whether to always compute whether a function performs a tensor computation.
	 */
	public void setAlwaysCheckTensorComputation(boolean alwaysCheckTensorComputation) {
		this.alwaysCheckTensorComputation = alwaysCheckTensorComputation;
	}

	public boolean getAlwaysCheckEagerOnlyCalls() {
		return this.alwaysCheckEagerOnlyCalls;
	}

	/**
	 * Force the eager-only-API check (issue 363) on every candidate, not only tensor-parameter ones. Off by default: the check only affects
	 * a transformation decision when the function has a tensor parameter, so this is for measurement (reporting eager-only calls
	 * corpus-wide), mirroring {@code alwaysCheckTensorComputation}.
	 *
	 * @param alwaysCheckEagerOnlyCalls Whether to always compute whether a function calls an eager-only API.
	 */
	public void setAlwaysCheckEagerOnlyCalls(boolean alwaysCheckEagerOnlyCalls) {
		this.alwaysCheckEagerOnlyCalls = alwaysCheckEagerOnlyCalls;
	}

	public boolean getAlwaysCheckNumpyCalls() {
		return this.alwaysCheckNumpyCalls;
	}

	/**
	 * Force the parameter-flow numpy check (issue 740) on every candidate, not only tensor-parameter ones. Off by default: the check only
	 * affects a transformation decision when the function has a tensor parameter, so this is for measurement (reporting parameter-flow
	 * numpy use corpus-wide), mirroring {@code alwaysCheckEagerOnlyCalls}.
	 *
	 * @param alwaysCheckNumpyCalls Whether to always compute whether a function applies numpy to its parameters.
	 */
	public void setAlwaysCheckNumpyCalls(boolean alwaysCheckNumpyCalls) {
		this.alwaysCheckNumpyCalls = alwaysCheckNumpyCalls;
	}

	/**
	 * Resolves a script name the analysis reports to a path relative to the project's directory.
	 *
	 * @param project The project.
	 * @param script The script's name, as the analysis reports it: absolute, or relative to the directory the engine collects the project's
	 *        scripts from.
	 * @return The script's path relative to the project's directory, or {@code null} if it is not within the project.
	 */
	private static IPath projectRelative(IProject project, String script) {
		// The directory the engine collects the project's scripts from, which the analysis names them against.
		IPath location = getPath(project);
		IPath path = org.eclipse.core.runtime.Path.fromOSString(script);
		IPath absolute = path.isAbsolute() ? path : location.append(path);

		return location.isPrefixOf(absolute) && absolute.toFile().isFile() ? absolute.makeRelativeTo(location) : null;
	}

	/**
	 * Whether a script that no PYTHONPATH entry contains is left out of the analysis rather than failing its project (issue 990).
	 *
	 * @return True iff such scripts are skipped.
	 */
	public boolean getSkipScriptsOutsidePythonPath() {
		return this.skipScriptsOutsidePythonPath;
	}

	/**
	 * Sets whether a script that no PYTHONPATH entry contains is left out of the analysis rather than failing its project (issue 990). Off
	 * by default: such a script means the project's source folders do not cover its code, which the project's owner should decide about.
	 * Either way the script is named: a failure's message names it, and a skipped script is logged, reported as a warning in the
	 * refactoring status, and listed by {@link #getProjectToSkippedScripts()}.
	 *
	 * @param skipScriptsOutsidePythonPath Whether to skip such scripts.
	 */
	public void setSkipScriptsOutsidePythonPath(boolean skipScriptsOutsidePythonPath) {
		this.skipScriptsOutsidePythonPath = skipScriptsOutsidePythonPath;
	}

	/**
	 * Returns each project's scripts that were left out of the analysis because no PYTHONPATH entry contains them (issue 990).
	 *
	 * @return The skipped scripts, relative to each project's directory.
	 */
	public Map<IProject, List<String>> getProjectToSkippedScripts() {
		return this.projectToSkippedScripts;
	}

	public boolean getAlwaysCheckStaticShapeReads() {
		return this.alwaysCheckStaticShapeReads;
	}

	/**
	 * Force the statically-read-axis check (issue 811) on every candidate, not only tensor-parameter ones. Off by default: the check only
	 * affects a transformation decision when a signature would be emitted for a tensor-parameter candidate, so this is for measurement
	 * (reporting static shape reads corpus-wide), mirroring {@code alwaysCheckNumpyCalls}.
	 *
	 * @param alwaysCheckStaticShapeReads Whether to always compute whether a statically-read axis is unresolved.
	 */
	public void setAlwaysCheckStaticShapeReads(boolean alwaysCheckStaticShapeReads) {
		this.alwaysCheckStaticShapeReads = alwaysCheckStaticShapeReads;
	}

	public boolean getAlwaysCheckStaleVariableReads() {
		return this.alwaysCheckStaleVariableReads;
	}

	/**
	 * Force the stale-variable-read check (issue 822) on every candidate, not only tensor-parameter ones. Off by default; for measurement
	 * (reporting the stale-snapshot idiom corpus-wide), mirroring {@code alwaysCheckStaticShapeReads}.
	 *
	 * @param alwaysCheckStaleVariableReads Whether to always compute whether a stale variable snapshot reaches a consumer.
	 */
	public void setAlwaysCheckStaleVariableReads(boolean alwaysCheckStaleVariableReads) {
		this.alwaysCheckStaleVariableReads = alwaysCheckStaleVariableReads;
	}

	public boolean getAlwaysCheckTensorIteration() {
		return this.alwaysCheckTensorIteration;
	}

	/**
	 * Force the tensor-iteration check (issue 830) on every candidate, not only tensor-parameter ones. Off by default; for measurement,
	 * mirroring {@code alwaysCheckStaleVariableReads}.
	 *
	 * @param alwaysCheckTensorIteration Whether to always compute whether a tensor parameter is iterated.
	 */
	public void setAlwaysCheckTensorIteration(boolean alwaysCheckTensorIteration) {
		this.alwaysCheckTensorIteration = alwaysCheckTensorIteration;
	}

	public boolean getAlwaysCheckKerasSymbolicArguments() {
		return this.alwaysCheckKerasSymbolicArguments;
	}

	/**
	 * Force the Keras symbolic-argument check (issue 887) on every candidate, not only tensor-parameter ones. Off by default; for
	 * measurement, mirroring {@code alwaysCheckTensorIteration}.
	 *
	 * @param alwaysCheckKerasSymbolicArguments Whether to always compute whether a call site passes a {@code KerasTensor}.
	 */
	public void setAlwaysCheckKerasSymbolicArguments(boolean alwaysCheckKerasSymbolicArguments) {
		this.alwaysCheckKerasSymbolicArguments = alwaysCheckKerasSymbolicArguments;
	}

	@Override
	public boolean isApplicable() throws CoreException {
		// TODO Auto-generated method stub
		return true;
	}

	@Override
	public RefactoringParticipant[] loadParticipants(RefactoringStatus status, SharableParticipants sharedParticipants)
			throws CoreException {
		// TODO Auto-generated method stub
		return new RefactoringParticipant[0];
	}

	protected Map<IProject, PythonSSAPropagationCallGraphBuilder> getProjectToCallGraphBuilder() {
		return projectToCallGraphBuilder;
	}

	protected Map<IProject, Map<CGNode, OrdinalSet<PointerKey>>> getProjectToMod() {
		return projectToMod;
	}

	protected Map<IProject, CallGraph> getProjectToCallGraph() {
		return projectToCallGraph;
	}

	protected boolean getDumpCallGraph() {
		return dumpCallGraph;
	}

	public Map<IProject, TensorTypeAnalysis> getProjectToTensorTypeAnalysis() {
		return projectToTensorTypeAnalysis;
	}

	/**
	 * True iff project functions should be processed in parallel. Otherwise, they are processed sequentially.
	 *
	 * @return True iff project functions should be processed in parallel.
	 */
	private boolean getProcessFunctionsInParallel() {
		return this.processFunctionsInParallel;
	}

	/**
	 * True iff we should implicitly consider test cases as entry points in the {@link CallGraph} construction.
	 *
	 * @return True iff entry points from tests are considered.
	 */
	protected boolean getUseTestEntryPoints() {
		return useTestEntryPoints;
	}

	/**
	 * Returns true iff we should follow type hints regardless of any hybridization arguments.
	 *
	 * @return True iff we should follow type hints regardless of any hybridization arguments.
	 */
	public boolean getAlwaysFollowTypeHints() {
		return alwaysFollowTypeHints;
	}

	/**
	 * Returns true iff we should use context to determine tensor types.
	 *
	 * @return True iff we should use context to determine tensor types.
	 */
	public boolean getUseSpeculativeAnalysis() {
		return this.useSpeculativeAnalysis;
	}
}
