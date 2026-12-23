package edu.cuny.hunter.hybridize.eval.handlers;

import static edu.cuny.hunter.hybridize.core.utils.Util.createHybridizeFunctionRefactoring;
import static org.eclipse.core.runtime.Platform.getLog;
import static org.python.pydev.plugin.nature.PythonNature.PYTHON_NATURE_ID;

import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Properties;
import java.util.Set;
import java.util.function.Predicate;
import java.util.stream.Collectors;

import org.apache.commons.csv.CSVPrinter;
import org.eclipse.core.commands.ExecutionEvent;
import org.eclipse.core.commands.ExecutionException;
import org.eclipse.core.resources.IProject;
import org.eclipse.core.resources.IProjectNature;
import org.eclipse.core.resources.IResource;
import org.eclipse.core.resources.IncrementalProjectBuilder;
import org.eclipse.core.resources.ResourcesPlugin;
import org.eclipse.core.runtime.CoreException;
import org.eclipse.core.runtime.ILog;
import org.eclipse.core.runtime.IPath;
import org.eclipse.core.runtime.IProgressMonitor;
import org.eclipse.core.runtime.IStatus;
import org.eclipse.core.runtime.NullProgressMonitor;
import org.eclipse.core.runtime.Status;
import org.eclipse.core.runtime.SubMonitor;
import org.eclipse.core.runtime.jobs.Job;
import org.eclipse.jface.viewers.ISelection;
import org.eclipse.jface.viewers.IStructuredSelection;
import org.eclipse.ltk.core.refactoring.Change;
import org.eclipse.ltk.core.refactoring.RefactoringStatus;
import org.eclipse.ltk.core.refactoring.RefactoringStatusEntry;
import org.eclipse.ltk.core.refactoring.participants.ProcessorBasedRefactoring;
import org.eclipse.ui.ISources;
import org.eclipse.ui.handlers.HandlerUtil;
import org.python.pydev.navigator.elements.PythonSourceFolder;
import org.python.pydev.plugin.nature.PythonNature;

import com.google.common.collect.Sets;
import com.google.common.collect.Sets.SetView;

import edu.cuny.citytech.refactoring.common.core.TimeCollector;
import edu.cuny.citytech.refactoring.common.eval.handlers.EvaluateRefactoringHandler;
import edu.cuny.hunter.hybridize.core.analysis.DepthLimitedPoint;
import edu.cuny.hunter.hybridize.core.analysis.Function;
import edu.cuny.hunter.hybridize.core.analysis.Function.HybridizationParameters;
import edu.cuny.hunter.hybridize.core.analysis.InputSignature;
import edu.cuny.hunter.hybridize.core.analysis.LostPyDevAnswerError;
import edu.cuny.hunter.hybridize.core.analysis.Parameter;
import edu.cuny.hunter.hybridize.core.analysis.Parameter.TensorTypeDimensionRow;
import edu.cuny.hunter.hybridize.core.analysis.PreconditionSuccess;
import edu.cuny.hunter.hybridize.core.analysis.Refactoring;
import edu.cuny.hunter.hybridize.core.analysis.Transformation;
import edu.cuny.hunter.hybridize.core.refactorings.HybridizeFunctionRefactoringProcessor;
import edu.cuny.hunter.hybridize.core.utils.Util;
import edu.cuny.hunter.hybridize.core.utils.Util.AstManagerWait;
import edu.cuny.hunter.hybridize.core.utils.Util.CollectedCalls;
import edu.cuny.hunter.hybridize.eval.config.EvaluationOption;

public class EvaluateHybridizeFunctionRefactoringHandler extends EvaluateRefactoringHandler {

	private static final boolean BUILD_WORKSPACE = false;

	private static final ILog LOG = getLog(EvaluateHybridizeFunctionRefactoringHandler.class);

	private static final String RESULTS_CSV_FILENAME = "results.csv";

	private static final String FUNCTIONS_CSV_FILENAME = "functions.csv";

	private static final String CANDIDATES_CSV_FILENAME = "candidate_functions.csv";

	/**
	 * One row per candidate function able to carry an {@code input_signature}: left decorated with {@code @tf.function} after the
	 * refactoring (#1167), with parameters other than {@code self} and defaulted ones that are tensors, tensor-like, or receive only Python
	 * numbers, strings or non-ragged lists of numbers, and with no {@code **kwargs} and no keyword-only parameter without a default
	 * (#1400); see {@link Function#isSignatureCandidate()}.
	 */
	private static final String SIGNATURE_CANDIDATES_CSV_FILENAME = "signature_candidates.csv";

	private static final String TRANSFORMATIONS_CSV_FILENAME = "transformations.csv";

	private static final String OPTMIZABLE_CSV_FILENAME = "optimizable.csv";

	private static final String NONOPTMIZABLE_CSV_FILENAME = "nonoptimizable.csv";

	private static final String FAILED_PRECONDITIONS_CSV_FILENAME = "failed_preconditions.csv";

	private static final String STATUS_CSV_FILENAME = "statuses.csv";

	private static final String DECORATOR_CSV_FILENAME = "decorators.csv";

	private static final String CALL_CSV_FILENAME = "calls.csv";

	private static final String[] CALLS_HEADER = { "subject", "callee", "expr" };

	/**
	 * One row per project whose calls are collected (issue 1360): how many of its call expressions were resolved, left unresolved, and
	 * skipped on an error, so that a drop in {@code calls.csv} is visible without the log, and whether PyDev had restored its modules when
	 * they were collected, so that calls left unresolved for want of them can be told from a project with none to resolve. Kept apart from
	 * {@code calls.csv} and {@code results.csv}, whose headers downstream readers match exactly.
	 */
	private static final String CALLS_SUMMARY_CSV_FILENAME = "calls_summary.csv";

	private static final String[] CALLS_SUMMARY_HEADER = { "subject", "resolved calls", "unresolved calls", "calls skipped on error",
			"ast manager ready", "ast manager wait ms" };

	private static final String BLOCKED_PARAMETERS_CSV_FILENAME = "blocked_parameters.csv";

	/**
	 * One row per {@code TensorSpec} of a modeled input signature (#854). Signature absence is recorded in {@code signature_absences.csv},
	 * not here.
	 * <p>
	 * MODELED, not emitted, and the distinction is the one readers get wrong. A row means the analysis built a {@code TensorSpec} for that
	 * parameter, not that the tool wrote a signature into the source. The loop is over every considered function, with no optimizability
	 * gate, so a function that fails a precondition still contributes rows. Whether a modeled spec belongs to a function that passes the
	 * preconditions is {@code optimizable.csv} and {@code nonoptimizable.csv}'s question, answerable by joining on the primary key columns
	 * every emitted CSV shares. In a tool whose purpose is emitting signatures into code, "emitted" reads as "written into the source",
	 * which is what this file does not record; {@code UNMODELED} in {@code signature_absences.csv} is the same vocabulary from the other
	 * side (#958).
	 */
	private static final String TENSOR_SPECS_CSV_FILENAME = "tensor_specs.csv";

	/**
	 * One row per recorded input-signature absence (#854): the non-spec disposition rows that lived in this file's predecessor
	 * ({@code input_signatures.csv}), split out so {@code tensor_specs.csv} carries specs only. Together the two files partition the
	 * predecessor's rows and preserve the #816 invariant (added by #818) that every considered function contributes at least one row.
	 */
	private static final String SIGNATURE_ABSENCES_CSV_FILENAME = "signature_absences.csv";

	/** The name of the Markdown file documenting each emitted CSV's row key, written beside the CSVs (#854). */
	private static final String README_FILENAME = "README.md";

	private static final String PARAMETERS_CSV_FILENAME = "parameters.csv";

	private static final String PARAMETER_DIMENSIONS_CSV_FILENAME = "parameter_dimensions.csv";

	/**
	 * The per-point export of the depth-limited signal (#670): one row per points-to result the tensor analysis abandoned at the targeted
	 * CFA depth limit, so an operator can see where raising a project's {@code targetedCfaDepth} may recover precision.
	 */
	private static final String DEPTH_LIMITED_CSV_FILENAME = "depth_limited.csv";

	/**
	 * The scripts left out of the analysis because no PYTHONPATH entry contains them, when
	 * {@link EvaluationOption#SKIP_SCRIPTS_OUTSIDE_PYTHON_PATH} is on (issue 990): one row per script, so a skip is never silent.
	 */
	private static final String SKIPPED_SCRIPTS_CSV_FILENAME = "skipped_scripts.csv";

	/** The {@code eval.properties} key for the targeted k-CFA depth; also the suffix of its system-property key. */
	private static final String TARGETED_CFA_DEPTH_PROPERTY_KEY = "targetedCfaDepth";

	/**
	 * The targeted k-CFA depth system-property key: {@link EvaluationOption#PREFIX} prepended to {@link #TARGETED_CFA_DEPTH_PROPERTY_KEY}.
	 */
	private static final String TARGETED_CFA_DEPTH_KEY = EvaluationOption.PREFIX + TARGETED_CFA_DEPTH_PROPERTY_KEY;

	private static String[] buildAttributeColumnNames(String... additionalColumnNames) {
		// The beginning line and the definition ordinal are both KEY columns, not informational ones: Python legally rebinds one name
		// in one module, and without them the identity columns cannot tell the twin definitions apart (#860). They are kept side by
		// side because they fail differently. The line is where a person looks and is stable while a file is not transformed; the
		// ordinal survives the transformation, which inserts decorator lines above definitions and so moves every line below them
		// (Input-Signature-Evaluation#123). A consumer joining against a transformed tree must key on the ordinal.
		String[] primaryColumns = new String[] { "subject", "function", "module", "relative path", "beginning line", "definition ordinal" };
		List<String> ret = new ArrayList<>(Arrays.asList(primaryColumns));
		ret.addAll(Arrays.asList(additionalColumnNames));
		return ret.toArray(String[]::new);
	}

	private static Object[] buildAttributeColumnValues(Function function, Object... additionalColumnValues) {
		IProject project = function.getProject();
		Path relativePath = project.getLocation().toFile().toPath().relativize(function.getContainingFile().toPath());
		Object[] primaryColumns = new Object[] { project.getName(), function.getIdentifier(), function.getContainingModuleName(),
				relativePath, function.getBeginningLineNumber(), function.getDefinitionOrdinal() };
		List<Object> ret = new ArrayList<>(Arrays.asList(primaryColumns));
		ret.addAll(Arrays.asList(additionalColumnValues));
		return ret.toArray(Object[]::new);
	}

	private boolean alwaysCheckPythonSideEffects = Boolean.getBoolean(EvaluationOption.ALWAYS_CHECK_PYTHON_SIDE_EFFECTS.key());

	private boolean alwaysCheckRecursion = Boolean.getBoolean(EvaluationOption.ALWAYS_CHECK_RECURSION.key());

	private boolean alwaysCheckTensorComputation = Boolean.getBoolean(EvaluationOption.ALWAYS_CHECK_TENSOR_COMPUTATION.key());

	private boolean alwaysCheckEagerOnlyCalls = Boolean.getBoolean(EvaluationOption.ALWAYS_CHECK_EAGER_ONLY_CALLS.key());

	private boolean alwaysCheckNumpyCalls = Boolean.getBoolean(EvaluationOption.ALWAYS_CHECK_NUMPY_CALLS.key());

	private boolean alwaysCheckStaticShapeReads = Boolean.getBoolean(EvaluationOption.ALWAYS_CHECK_STATIC_SHAPE_READS.key());

	private boolean alwaysCheckStaleVariableReads = Boolean.getBoolean(EvaluationOption.ALWAYS_CHECK_STALE_VARIABLE_READS.key());

	private boolean alwaysCheckTensorIteration = Boolean.getBoolean(EvaluationOption.ALWAYS_CHECK_TENSOR_ITERATION.key());

	private boolean alwaysCheckKerasSymbolicArguments = Boolean.getBoolean(EvaluationOption.ALWAYS_CHECK_KERAS_SYMBOLIC_ARGUMENTS.key());

	private boolean skipScriptsOutsidePythonPath = Boolean.getBoolean(EvaluationOption.SKIP_SCRIPTS_OUTSIDE_PYTHON_PATH.key());

	private boolean processFunctionsInParallel = Boolean.getBoolean(EvaluationOption.PROCESS_FUNCTIONS_IN_PARALLEL.key());

	private boolean useTestEntrypoints = Boolean.getBoolean(EvaluationOption.USE_TEST_ENTRYPOINTS.key());

	private boolean alwaysFollowTypeHints = Boolean.getBoolean(EvaluationOption.ALWAYS_FOLLOW_TYPE_HINTS.key());

	private boolean useSpeculativeAnalysis = Boolean.getBoolean(EvaluationOption.USE_SPECULATIVE_ANALYSIS.key());

	/**
	 * True iff the refactoring should emit an inferred {@code input_signature=...} keyword into the generated {@code @tf.function}
	 * decorator. Off by default; set via the {@code edu.cuny.hunter.hybridize.eval.inferInputSignatures} system property.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/481">Issue 481</a>
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/563">Issue 563</a>
	 */
	private boolean inferInputSignatures = Boolean.getBoolean(EvaluationOption.INFER_INPUT_SIGNATURES.key());

	/**
	 * The global targeted k-CFA depth, set via the {@code edu.cuny.hunter.hybridize.eval.targetedCfaDepth} system property and defaulting
	 * to {@link HybridizeFunctionRefactoringProcessor#DEFAULT_TARGETED_CFA_DEPTH}. A per-project {@code eval.properties}
	 * {@code targetedCfaDepth} entry overrides this for that project; see {@link #getTargetedCfaDepth(IProject)}.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/600">Issue 600</a>
	 */
	private int targetedCfaDepth = Integer.getInteger(TARGETED_CFA_DEPTH_KEY,
			HybridizeFunctionRefactoringProcessor.DEFAULT_TARGETED_CFA_DEPTH);

	@Override
	public Object execute(ExecutionEvent event) throws ExecutionException {
		Job.create("Evaluating Hybridize Functions refactoring...", monitor -> {
			try {
				return evaluate(getSelectedPythonProjectsFromEvent(event), monitor);
			} catch (CoreException | ExecutionException e) {
				return Status.error("Could not determine the projects to evaluate.", e);
			}
		}).schedule();

		return null;
	}

	/**
	 * Runs the evaluation over the given projects, writing the result CSVs. This is the UI-independent core of {@link #execute}: the
	 * handler supplies the workbench selection, but a headless entry point can supply an args-derived project set. Configuration is read
	 * from the {@code edu.cuny.hunter.hybridize.eval.*} system properties, so it needs no UI.
	 *
	 * @param pythonProjects The Python projects to evaluate.
	 * @param monitor The progress monitor.
	 * @return An {@link IStatus} describing the outcome.
	 */
	public IStatus evaluate(IProject[] pythonProjects, IProgressMonitor monitor) {
		List<String> resultsHeader = new ArrayList<>(
				Arrays.asList("subject", "functions", "optimization available functions", "optimizable functions", "failed preconditions",
						"signature candidate functions", "hybridized functions with input signature"));

		for (Refactoring refactoring : Refactoring.values())
			resultsHeader.add(refactoring.toString());

		for (PreconditionSuccess preconditionSuccess : PreconditionSuccess.values())
			resultsHeader.add(preconditionSuccess.toString());

		for (Transformation transformation : Transformation.values())
			resultsHeader.add(transformation.toString());

		String[] experimentalSettingsHeader = new String[] { "side-effects", "recursion", "tensor computation", "eager-only calls",
				"numpy calls", "static shape reads", "stale variable reads", "tensor iteration", "keras symbolic arguments", "type hints",
				"parallel", "speculative", "test entrypoints", "infer input signatures", "targeted CFA depth" };
		resultsHeader.addAll(Arrays.asList(experimentalSettingsHeader));

		// The count of points-to results abandoned at the targeted CFA depth (#670); per-point rows are in depth_limited.csv.
		resultsHeader.add("depth-limited results");

		resultsHeader.add("time (s)");

		HybridizeFunctionRefactoringProcessor processor = null;
		List<String> failedProjects = new ArrayList<>();

		try (CSVPrinter resultsPrinter = createCSVPrinter(RESULTS_CSV_FILENAME, resultsHeader.toArray(String[]::new));
				CSVPrinter functionsPrinter = createCSVPrinter(FUNCTIONS_CSV_FILENAME, buildFunctionAttributeColumnNames());
				CSVPrinter candidatesPrinter = createCSVPrinter(CANDIDATES_CSV_FILENAME, buildAttributeColumnNames());
				CSVPrinter signatureCandidatesPrinter = createCSVPrinter(SIGNATURE_CANDIDATES_CSV_FILENAME, buildAttributeColumnNames());
				CSVPrinter transformationsPrinter = createCSVPrinter(TRANSFORMATIONS_CSV_FILENAME,
						buildAttributeColumnNames("transformation"));
				CSVPrinter optimizableFunctionPrinter = createCSVPrinter(OPTMIZABLE_CSV_FILENAME, buildAttributeColumnNames());
				CSVPrinter nonOptimizableFunctionPrinter = createCSVPrinter(NONOPTMIZABLE_CSV_FILENAME, buildAttributeColumnNames());
				CSVPrinter errorPrinter = createCSVPrinter(FAILED_PRECONDITIONS_CSV_FILENAME,
						buildAttributeColumnNames("refactoring", "severity", "code", "message"));
				CSVPrinter statusPrinter = createCSVPrinter(STATUS_CSV_FILENAME,
						buildAttributeColumnNames("refactoring", "severity", "code", "message"));
				CSVPrinter decoratorPrinter = createCSVPrinter(DECORATOR_CSV_FILENAME, buildAttributeColumnNames("decorator"));
				CSVPrinter callPrinter = createCSVPrinter(CALL_CSV_FILENAME, CALLS_HEADER);
				CSVPrinter callsSummaryPrinter = createCSVPrinter(CALLS_SUMMARY_CSV_FILENAME, CALLS_SUMMARY_HEADER);
				CSVPrinter blockedParametersPrinter = createCSVPrinter(BLOCKED_PARAMETERS_CSV_FILENAME,
						buildAttributeColumnNames("param index", "param name", "absence reason"));
				CSVPrinter tensorSpecsPrinter = createCSVPrinter(TENSOR_SPECS_CSV_FILENAME,
						buildAttributeColumnNames("param index", "source", "dtype", "shape"));
				CSVPrinter signatureAbsencesPrinter = createCSVPrinter(SIGNATURE_ABSENCES_CSV_FILENAME,
						buildAttributeColumnNames("param index", "source", "absence reason"));
				CSVPrinter parametersPrinter = createCSVPrinter(PARAMETERS_CSV_FILENAME,
						buildAttributeColumnNames("param index", "param name", "is tensor", "is tensor basis", "is container",
								"tensor types", "container element types"));
				CSVPrinter parameterDimensionsPrinter = createCSVPrinter(PARAMETER_DIMENSIONS_CSV_FILENAME,
						buildAttributeColumnNames("param index", "param name", "is container", "container position", "type ordinal", "rank",
								"dim index", "dim class", "dtype", "dtype top"));
				CSVPrinter depthLimitedPrinter = createCSVPrinter(DEPTH_LIMITED_CSV_FILENAME,
						new String[] { "subject", "method", "value number", "call string length" });
				CSVPrinter skippedScriptsPrinter = createCSVPrinter(SKIPPED_SCRIPTS_CSV_FILENAME, new String[] { "subject", "script" });) {
			writeReadme();

			// PyDev restores each project's modules in a job of its own once the project is imported or opened, and its lookups fail
			// until it's done (issue 1360). Wait for each project here, before any lookup, rather than leaving it to whichever lookup
			// happens to come first.
			Map<IProject, AstManagerWait> astManagerWaits = new HashMap<>();

			for (IProject project : pythonProjects) {
				PythonNature nature = PythonNature.getPythonNature(project);

				if (nature != null)
					astManagerWaits.put(project, Util.waitForAstManager(nature, Util.AST_MANAGER_TIMEOUT));
			}

			if (BUILD_WORKSPACE) {
				// build the workspace.
				monitor.beginTask("Building workspace ...", IProgressMonitor.UNKNOWN);
				ResourcesPlugin.getWorkspace().build(IncrementalProjectBuilder.FULL_BUILD, monitor.slice(IProgressMonitor.UNKNOWN));
			}

			monitor.beginTask("Analyzing projects...", pythonProjects.length);

			for (IProject project : pythonProjects) {
				// Per-project isolation: record and skip a single project's failure rather than aborting the whole run.
				List<Object> resultsRecord = new ArrayList<>();

				try {
					if (!(project.isOpen() && project.exists() && project.hasNature(PYTHON_NATURE_ID)
							&& project.isNatureEnabled(PYTHON_NATURE_ID)))
						throw new IllegalStateException("Python project: " + project.getName() + " must be open and must exist.");

					// subject.
					resultsRecord.add(project.getName());

					// calls.
					if (Boolean.getBoolean(EvaluationOption.OUTPUT_CALLS.key()))
						printCalls(callPrinter, callsSummaryPrinter, project,
								astManagerWaits.getOrDefault(project, AstManagerWait.NOT_WAITED), monitor.slice(IProgressMonitor.UNKNOWN));

					// set up analysis for single project.
					int targetedCfaDepth = getTargetedCfaDepth(project);
					TimeCollector resultsTimeCollector = new TimeCollector();

					resultsTimeCollector.start();
					processor = createHybridizeFunctionRefactoring(new IProject[] { project }, this.getAlwaysCheckPythonSideEffects(),
							this.getProcessFunctionsInParallel(), this.getAlwaysCheckRecusion(), this.getUseTestEntrypoints(),
							this.getAlwaysFollowTypeHints(), this.getUseSpeculativeAnalysis(), this.getInferInputSignatures());
					processor.setTargetedCfaDepth(targetedCfaDepth);
					processor.setAlwaysCheckTensorComputation(this.getAlwaysCheckTensorComputation());
					processor.setAlwaysCheckEagerOnlyCalls(this.getAlwaysCheckEagerOnlyCalls());
					processor.setAlwaysCheckNumpyCalls(this.getAlwaysCheckNumpyCalls());
					processor.setAlwaysCheckStaticShapeReads(this.getAlwaysCheckStaticShapeReads());
					processor.setAlwaysCheckStaleVariableReads(this.getAlwaysCheckStaleVariableReads());
					processor.setAlwaysCheckTensorIteration(this.getAlwaysCheckTensorIteration());
					processor.setAlwaysCheckKerasSymbolicArguments(this.getAlwaysCheckKerasSymbolicArguments());
					processor.setSkipScriptsOutsidePythonPath(this.getSkipScriptsOutsidePythonPath());
					resultsTimeCollector.stop();

					// run the precondition checking.
					RefactoringStatus status = null;
					ProcessorBasedRefactoring refactoring = new ProcessorBasedRefactoring(processor);

					if (shouldPerformAnalysis()) {
						resultsTimeCollector.start();
						status = refactoring.checkAllConditions(new NullProgressMonitor());
						resultsTimeCollector.stop();

						// A lookup that lost its answer stops the run, rather than only this project (#1121).
						rethrowLostPyDevAnswer(status);

						LOG.info("Preconditions " + (status.isOK() ? "passed" : "failed") + ".");
					} else
						status = new RefactoringStatus();

					// functions.
					Set<Function> functions = processor.getFunctions();
					resultsRecord.add(functions.size());

					// decorators. Printed before any other per-function output, since a decorator whose name can't be resolved here is
					// recorded as a status entry on its function (#1121), and every CSV that reports statuses must see it.
					printDecorators(decoratorPrinter, functions, monitor.slice(IProgressMonitor.UNKNOWN));

					for (Function func : functions) {
						printFunction(functionsPrinter, func);
						printBlockedParameters(blockedParametersPrinter, func);
						printTensorSpecs(tensorSpecsPrinter, func);
						printSignatureAbsences(signatureAbsencesPrinter, func);
						printParameters(parametersPrinter, func);
						printParameterDimensions(parameterDimensionsPrinter, func);
					}

					// optimization available functions. These are the "filtered" functions. We consider functions to be candidates iff they
					// have a tensor-like parameter or are currently hybrid.
					Set<Function> candidates = functions.stream().filter(Function::isHybridizationAvailable).filter(
							f -> f.isHybrid() != null && f.isHybrid() || f.getHasTensorParameter() != null && f.getHasTensorParameter())
							.collect(Collectors.toSet());
					resultsRecord.add(candidates.size()); // number.

					// candidate functions.
					for (Function function : candidates) {
						candidatesPrinter.printRecord(buildAttributeColumnValues(function));

						// transformations.
						for (Transformation transformation : function.getTransformations())
							transformationsPrinter.printRecord(buildAttributeColumnValues(function, transformation));
					}

					// optimizable candidate functions.
					Set<Function> optimizableFunctions = Sets.intersection(candidates, processor.getOptimizableFunctions());
					resultsRecord.add(optimizableFunctions.size()); // number.

					for (Function function : optimizableFunctions)
						optimizableFunctionPrinter.printRecord(buildAttributeColumnValues(function));

					// failed functions.
					SetView<Function> failures = Sets.difference(candidates, optimizableFunctions);

					for (Function function : failures)
						nonOptimizableFunctionPrinter.printRecord(buildAttributeColumnValues(function));

					// failed preconditions.
					Collection<RefactoringStatusEntry> errorEntries = getRefactoringStatusEntries(failures,
							RefactoringStatusEntry::isError);

					resultsRecord.add(errorEntries.size()); // number.

					printStatuses(errorPrinter, errorEntries);

					// signature candidate functions: the candidates able to carry an `input_signature` (#1167, #1400).
					Set<Function> signatureCandidates = candidates.stream().filter(Function::isSignatureCandidate)
							.collect(Collectors.toSet());
					resultsRecord.add(signatureCandidates.size()); // number.

					for (Function function : signatureCandidates)
						signatureCandidatesPrinter.printRecord(buildAttributeColumnValues(function));

					// hybridized functions with input signature: the conversions whose new decorator carries an `input_signature`. With the
					// RECONFIGURE count, these are the signatures the refactoring adds or changes (#1167).
					resultsRecord.add(candidates.stream().filter(Function::isHybridizedWithInputSignature).count());

					// general refactoring statuses.
					Set<RefactoringStatusEntry> generalEntries = getRefactoringStatusEntries(functions, x -> true);
					printStatuses(statusPrinter, generalEntries);

					// refactoring type counts.
					for (Refactoring refactoringKind : Refactoring.values())
						resultsRecord.add(candidates.parallelStream().map(Function::getRefactoring)
								.filter(r -> Objects.equals(r, refactoringKind)).count());

					// precondition success counts.
					for (PreconditionSuccess preconditionSuccess : PreconditionSuccess.values())
						resultsRecord.add(candidates.parallelStream().map(Function::getPassingPrecondition)
								.filter(pp -> Objects.equals(pp, preconditionSuccess)).count());

					// transformation counts.
					for (Transformation transformation : Transformation.values())
						resultsRecord.add(candidates.parallelStream().map(Function::getTransformations).filter(Objects::nonNull)
								.flatMap(as -> as.parallelStream()).filter(a -> Objects.equals(a, transformation)).count());

					// side-effects.
					resultsRecord.add(this.getAlwaysCheckPythonSideEffects());

					// recursion.
					resultsRecord.add(this.getAlwaysCheckRecusion());

					// tensor computation.
					resultsRecord.add(this.getAlwaysCheckTensorComputation());

					// eager-only calls.
					resultsRecord.add(this.getAlwaysCheckEagerOnlyCalls());

					// numpy calls.
					resultsRecord.add(this.getAlwaysCheckNumpyCalls());

					// static shape reads.
					resultsRecord.add(this.getAlwaysCheckStaticShapeReads());

					// stale variable reads.
					resultsRecord.add(this.getAlwaysCheckStaleVariableReads());

					// tensor iteration.
					resultsRecord.add(this.getAlwaysCheckTensorIteration());

					// Keras symbolic arguments.
					resultsRecord.add(this.getAlwaysCheckKerasSymbolicArguments());

					// type hints.
					resultsRecord.add(this.getAlwaysFollowTypeHints());

					// parallel.
					resultsRecord.add(this.getProcessFunctionsInParallel());

					// speculative.
					resultsRecord.add(this.getUseSpeculativeAnalysis());

					// test entrypoints.
					resultsRecord.add(this.getUseTestEntrypoints());

					// infer input signatures.
					resultsRecord.add(this.getInferInputSignatures());

					// targeted CFA depth.
					resultsRecord.add(targetedCfaDepth);

					// The depth-limited signal (#670): count in results.csv, one row per abandoned points-to result in
					// depth_limited.csv.
					List<DepthLimitedPoint> depthLimitedPoints = processor.getDepthLimitedPoints().getOrDefault(project, List.of());
					resultsRecord.add(depthLimitedPoints.size());

					for (DepthLimitedPoint point : depthLimitedPoints)
						depthLimitedPrinter.printRecord(project.getName(), point.method(), point.valueNumber(), point.callStringLength());

					for (String script : processor.getProjectToSkippedScripts().getOrDefault(project, List.of()))
						skippedScriptsPrinter.printRecord(project.getName(), script);

					// actually perform the refactoring if there are no fatal
					// errors. Untimed: the results time is the analysis time, whether or not the change is performed.
					if (shouldPerformChange() && !status.hasFatalError()) {
						Change change = refactoring.createChange(monitor.slice(IProgressMonitor.UNKNOWN));
						change.perform(monitor.slice(IProgressMonitor.UNKNOWN));
					}

					// overall results time.
					resultsRecord.add(
							(resultsTimeCollector.getCollectedTime() - processor.getExcludedTimeCollector().getCollectedTime()) / 1000.0);

					// end the record.
					resultsPrinter.printRecord(resultsRecord);
				} catch (Throwable e) {
					// Per-project isolation (#689): a subject whose analysis throws, including a recoverable java.lang.Error such
					// as wala's UnimplementedError (wala/ML#616), is recorded and skipped rather than aborting the whole run. A
					// VirtualMachineError (OutOfMemoryError, StackOverflowError, ...) is rethrown: the JVM is then unrecoverable, so
					// isolating one subject and continuing would be meaningless.
					if (e instanceof VirtualMachineError vmError)
						throw vmError;

					// A PyDev lookup that lost its answer to a dead completion server is rethrown, too: the server serves every
					// project, so the run's results can't be trusted to be complete (#1121).
					if (e instanceof LostPyDevAnswerError lostAnswer)
						throw lostAnswer;

					LOG.error("Evaluation failed for project " + project.getName() + "; recording and skipping it.", e);
					failedProjects.add(project.getName() + " (" + e.getClass().getSimpleName()
							+ (e.getMessage() != null ? ": " + e.getMessage() : "") + ")");
				} finally {
					if (processor != null)
						processor.clearCaches();
				}

				monitor.worked(1);
			}
		} catch (LostPyDevAnswerError e) {
			// Logged by the processor where the check stopped, or, if it escaped later, wherever the returned status is logged.
			return Status.error("Evaluation aborted, and its results are incomplete: " + e.getMessage(), e);
		} catch (Exception e) {
			return Status.error("Encountered error with evaluation.", e);
		} finally {
			// clear cache.
			if (processor != null)
				processor.clearCaches();

			SubMonitor.done(monitor);
		}

		int failedCount = failedProjects.size();
		int succeededCount = pythonProjects.length - failedCount;

		if (failedCount > 0)
			return Status.warning("Evaluation completed: " + succeededCount + " of " + pythonProjects.length + " project(s) succeeded, "
					+ failedCount + " failed and were skipped: " + String.join(", ", failedProjects));

		return Status.info("Evaluation completed: all " + pythonProjects.length + " project(s) succeeded.");
	}

	/**
	 * Rethrows the {@link LostPyDevAnswerError} with which the given status's condition checking stopped, if any (#1121).
	 *
	 * @param status The status of the condition checking.
	 * @throws LostPyDevAnswerError If the condition checking stopped as a PyDev lookup lost its answer.
	 */
	private static void rethrowLostPyDevAnswer(RefactoringStatus status) {
		for (RefactoringStatusEntry entry : status.getEntries())
			if (entry.isFatalError() && entry.getData() instanceof LostPyDevAnswerError lostAnswer)
				throw lostAnswer;
	}

	private static boolean shouldPerformChange() {
		return Boolean.getBoolean(EvaluationOption.PERFORM_CHANGE.key());
	}

	private static boolean shouldPerformAnalysis() {
		return Boolean.getBoolean(EvaluationOption.PERFORM_ANALYSIS.key());
	}

	private static Set<RefactoringStatusEntry> getRefactoringStatusEntries(Set<Function> functionSet,
			Predicate<? super RefactoringStatusEntry> predicate) {
		return functionSet.parallelStream().map(Function::getStatus).flatMap(s -> Arrays.stream(s.getEntries())).filter(predicate)
				.collect(Collectors.toSet());
	}

	private static void printStatuses(CSVPrinter printer, Collection<RefactoringStatusEntry> entries) throws IOException {
		for (RefactoringStatusEntry entry : entries) {
			if (!entry.isFatalError()) {
				Object correspondingElement = entry.getData();

				if (!(correspondingElement instanceof Function))
					throw new IllegalStateException("The element: " + correspondingElement + " is not a Function. Instead, it is a: "
							+ correspondingElement.getClass());

				Function function = (Function) correspondingElement;

				printer.printRecord(buildAttributeColumnValues(function, function.getRefactoring(), entry.getSeverity(), entry.getCode(),
						entry.getMessage()));
			}
		}
	}

	private static void printDecorators(CSVPrinter printer, Set<Function> functions, IProgressMonitor monitor) throws IOException {
		SubMonitor progress = SubMonitor.convert(monitor, "Printing decorators", functions.size());

		for (Function function : functions) {
			Set<String> decoratorNames = function.getDecoratorNames(progress.split(1));
			for (String name : decoratorNames)
				printer.printRecord(buildAttributeColumnValues(function, name));
		}
	}

	/**
	 * Prints a row for each resolved call expression of the given project: its target's fully qualified name and the expression called.
	 * Prints, too, a row counting the project's call expressions that were resolved, left unresolved, and skipped on an error, with whether
	 * PyDev had restored the project's modules when they were collected and how long it was waited for in all.
	 *
	 * @param printer The printer to print the resolved call expressions to.
	 * @param summaryPrinter The printer to print the counts to.
	 * @param project The project whose calls to print.
	 * @param earlierWait The outcome of waiting for PyDev to restore the project's modules before evaluating it.
	 * @param monitor The progress monitor to use.
	 * @throws IOException If a row can't be printed or a file's contents can't be read.
	 * @throws ExecutionException If a file can't be parsed or its calls can't be visited.
	 * @throws CoreException If a file or folder can't be read.
	 */
	private static void printCalls(CSVPrinter printer, CSVPrinter summaryPrinter, IProject project, AstManagerWait earlierWait,
			IProgressMonitor monitor) throws IOException, ExecutionException, CoreException {
		CollectedCalls collected = Util.getCalls(project, monitor);

		for (Map.Entry<String, Set<String>> entry : collected.calls().entrySet())
			for (String expr : entry.getValue())
				printer.printRecord(project.getName(), entry.getKey(), expr);

		// What held when the calls were collected: the collection's own wait, if it waited, decides readiness.
		AstManagerWait wait = collected.astManagerWait().map(earlierWait::then).orElse(earlierWait);

		summaryPrinter.printRecord(project.getName(), collected.resolved(), collected.unresolved(), collected.skippedOnError(),
				wait.ready(), wait.elapsedMillis());
	}

	private static String[] buildFunctionAttributeColumnNames() {
		return buildAttributeColumnNames("method reference", "type reference", "method", "parameters", "tensor parameter",
				"varying primitive parameter", "hybrid", "side-effects", "recursive", "tensor computation", "eager-only calls",
				"numpy calls on parameters", "invalid name arguments", "unresolved statically-read axes", "stale variable reads",
				"tensor parameter iteration", "keras symbolic arguments", "caller covered", "autograph", "experimental_autograph_options",
				"experimental_follow_type_hints", "experimental_implements", "func", "input_signature", "supplied input_signature",
				"jit_compile", "reduce_retracing", "inferred input_signature", "input_signature relation", "input_signature absence reason",
				"refactoring", "passing precondition", "status", "tensor computation unresolved");
	}

	/**
	 * Writes {@value #README_FILENAME} beside the emitted CSVs, stating what a single row of each file is (#854). The CSVs append across
	 * runs; this file is instead rewritten each run, so it always reflects the current writer.
	 *
	 * @throws IOException If the file cannot be written.
	 */
	private static void writeReadme() throws IOException {
		Files.writeString(Path.of(README_FILENAME),
				"""
						# Evaluation output

						Emitted by the Hybridize Functions evaluator. The CSVs append across runs; this file is rewritten each run. Each file is
						named for what a single row is
						(<https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/854>). Function identity is the key
						(subject, function, module, relative path, beginning line): the line number is part of the key because Python legally
						rebinds one name in one module, and the name columns alone cannot tell such twins apart
						(<https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/860>):

						| File | One row per |
						| ---- | ----------- |
						| `results.csv` | evaluated project (subject). Its `signature candidate functions` column counts \
						`signature_candidates.csv`'s rows, and its `hybridized functions with input signature` column counts the candidates \
						converted to hybrid (`CONVERT_TO_HYBRID`) whose new decorator carries an `input_signature`; with the `RECONFIGURE` \
						count, these are the signatures the refactoring adds or changes. |
						| `functions.csv` | function considered by the refactoring. |
						| `candidate_functions.csv` | candidate function: one that is already hybrid or has a tensor-like parameter. |
						| `signature_candidates.csv` | candidate function able to carry an `input_signature`, whether or not the refactoring \
						gives it one. It is left decorated with `@tf.function` after the refactoring: converted to hybrid, or hybrid and \
						staying hybrid, whether reconfigured or kept because a precondition fails. Its parameters other than `self` and those \
						with a default are tensors, tensor-like, or receive only values TensorFlow converts to tensors: Python numbers, \
						strings, or lists of numbers, nested ones included when not ragged. It declares no `**kwargs` and no keyword-only parameter without \
						a default. A fact the analysis leaves unknown excludes the function. |
						| `transformations.csv` | (candidate function, transformation). |
						| `optimizable.csv` | candidate function passing the preconditions. |
						| `nonoptimizable.csv` | candidate function failing a precondition. |
						| `failed_preconditions.csv` | error-severity status entry of a failing candidate. |
						| `statuses.csv` | refactoring status entry of a considered function. |
						| `decorators.csv` | (function, decorator name). |
						| `calls.csv` | resolved call expression (emitted only when `outputCalls` is set). |
						| `calls_summary.csv` | project whose calls are collected: the number of its call expressions that were resolved, \
						left unresolved, and skipped on an error while resolving them (emitted only when `outputCalls` is set). Expressions \
						are counted one by one, while `calls.csv` has a row per distinct (callee, expression), so the resolved count can \
						exceed the project's rows there. `ast manager ready` is whether PyDev had restored the project's modules when its \
						calls were collected, which tells calls left unresolved for want of them from a project with none to resolve: it's \
						what the collection's own wait found, even if the evaluator's earlier wait for the project timed out, or, when the \
						project has no Python file to collect from, what the earlier wait found, and `false` if neither waited. \
						`ast manager wait ms` is how long both waits lasted in all, in milliseconds, and `0` if neither waited. |
						| `blocked_parameters.csv` | (parameter that blocked input-signature inference, absence reason): a parameter \
						for which several reasons hold has a row for each. |
						| `tensor_specs.csv` | `TensorSpec` of a modeled input signature, keyed by (function, source, param index). A signature \
						spans one row per non-`self` parameter, so per-signature facts (content, relation to a supplied signature, and absence \
						reason) are in `functions.csv`, not here. Modeled, not written into source: every considered function is included, \
						with no optimizability gate, so a function that failed a precondition still contributes rows. Join on the primary key \
						columns against `optimizable.csv` to restrict to functions that pass the preconditions. |
						| `signature_absences.csv` | recorded input-signature absence: a (blocking parameter, reason), one row for each \
						reason of a parameter for which several hold; a function-level reason; inference that never ran \
						(`NOT_ATTEMPTED`); or a supplied signature that could not be modeled (`UNMODELED`). Together with \
						`tensor_specs.csv`, every considered function contributes at least one row. |
						| `parameters.csv` | non-`self` declared parameter. |
						| `parameter_dimensions.csv` | (non-`self` parameter, inferred tensor type, dimension). |
						| `depth_limited.csv` | points-to result abandoned at the targeted CFA depth. |
						| `skipped_scripts.csv` | script left out as uncovered by any source folder (`skipScriptsOutsidePythonPath`). |
						""");
	}

	/**
	 * Emits one row per (parameter, reason) that blocked input-signature inference for the given function, naming the parameter and the
	 * {@link edu.cuny.hunter.hybridize.core.analysis.InferenceResult.AbsenceReason}, as {@code failed_preconditions.csv} has one row per
	 * failure. A parameter for which several reasons hold contributes a row for each, in the order the dispatch found them. Where the
	 * {@code functions.csv} {@code input_signature absence reason} column reports only the function's first blocking reason, this surfaces
	 * the per-parameter attribution (#654). Reads the memoized inference result without triggering inference, so it leaves the function's
	 * status untouched.
	 *
	 * @param printer The {@code blocked_parameters.csv} printer.
	 * @param function The function whose blocking parameters to emit.
	 * @throws IOException If a record cannot be written.
	 */
	private static void printBlockedParameters(CSVPrinter printer, Function function) throws IOException {
		for (var entry : function.getBlockingParameterReasons().entrySet())
			for (var reason : entry.getValue())
				printer.printRecord(buildAttributeColumnValues(function, entry.getKey().getIndex(), entry.getKey().getName(), reason));
	}

	/**
	 * Emits the function's input signatures at per-{@code TensorSpec} granularity into {@code tensor_specs.csv}, so downstream analysis is
	 * a group-by rather than a parse of the joined {@code input_signature} string in {@code functions.csv}. There is one row per
	 * non-{@code self} parameter of the inferred signature (source {@code "inferred"}) and of the developer-supplied signature (source
	 * {@code "supplied"}); every row is a {@code TensorSpec}, so a function without a modeled signature contributes none (#854). Its
	 * absence is instead recorded in {@code signature_absences.csv} (see {@link #printSignatureAbsences}); the two files partition the rows
	 * of the pre-#854 {@code input_signatures.csv}. The {@code dtype} and {@code shape} columns hold the raw per-parameter values, with
	 * rank and wildcard counts left to derive downstream. Reads the memoized inference result without recomputing, so it leaves the
	 * function's status untouched.
	 *
	 * @param printer The {@code tensor_specs.csv} printer.
	 * @param function The function whose per-parameter signatures to emit.
	 * @throws IOException If a record cannot be written.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/665">Issue 665</a>
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/854">Issue 854</a>
	 */
	private static void printTensorSpecs(CSVPrinter printer, Function function) throws IOException {
		// The non-self parameters in declaration order, aligned position-wise with InputSignature.getParameterSpecs().
		List<Parameter> parameters = function.getParameters().stream().filter(p -> !p.isSelf()).toList();

		if (function.getInferredInputSignature().isPresent())
			printSignatureRows(printer, function, parameters, function.getInferredInputSignature().get(), "inferred");

		HybridizationParameters hybridizationParameters = function.getHybridizationParameters();
		if (hybridizationParameters != null && hybridizationParameters.getSuppliedInputSignature().isPresent())
			printSignatureRows(printer, function, parameters, hybridizationParameters.getSuppliedInputSignature().get(), "supplied");
	}

	/**
	 * Emits one {@code signature_absences.csv} row per recorded input-signature absence for the given function: when inference was blocked,
	 * one row per (blocking parameter, reason) (source {@code "absent"}) carrying the
	 * {@link edu.cuny.hunter.hybridize.core.analysis.InferenceResult.AbsenceReason}, so a parameter for which several reasons hold
	 * contributes a row for each; a function-level absence (no blocking parameter) and inference that never ran each as a single
	 * {@code "absent"} row (the latter with reason {@code NOT_ATTEMPTED}); and a supplied signature that could not be fully modeled (e.g.,
	 * a name reference rather than a {@code TensorSpec} list) as a single {@code "supplied"} row with reason {@code UNMODELED}. These are
	 * exactly the non-spec rows of the pre-#854 {@code input_signatures.csv}, split out so {@code tensor_specs.csv} carries specs only;
	 * across the two files, every considered function still contributes at least one row, preserving #816's invariant (added by #818) that
	 * a function's absence from the transformed set is always explained by something present in the output. Reads the memoized inference
	 * result without recomputing, so it leaves the function's status untouched.
	 *
	 * @param printer The {@code signature_absences.csv} printer.
	 * @param function The function whose absence rows to emit.
	 * @throws IOException If a record cannot be written.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/816">Issue 816</a>
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/854">Issue 854</a>
	 */
	private static void printSignatureAbsences(CSVPrinter printer, Function function) throws IOException {
		if (function.getInferredInputSignature().isEmpty()) {
			if (!function.getBlockingParameterReasons().isEmpty())
				for (var entry : function.getBlockingParameterReasons().entrySet())
					for (var reason : entry.getValue())
						printer.printRecord(buildAttributeColumnValues(function, entry.getKey().getIndex(), "absent", reason));
			else if (function.getInferredInputSignatureAbsenceReason().isPresent())
				// A function-level absence (e.g., a speculative tensor parameter) blocks no individual parameter, so the
				// per-parameter loop above emits nothing for it.
				printer.printRecord(
						buildAttributeColumnValues(function, null, "absent", function.getInferredInputSignatureAbsenceReason().get()));
			else
				// Inference never ran: an earlier precondition stopped the function before any inference call site (whose failure
				// is in failed_preconditions.csv), or the run had inference disabled.
				printer.printRecord(buildAttributeColumnValues(function, null, "absent", "NOT_ATTEMPTED"));
		}

		HybridizationParameters hybridizationParameters = function.getHybridizationParameters();
		if (hybridizationParameters != null && hybridizationParameters.hasInputSignatureParam()
				&& hybridizationParameters.getSuppliedInputSignature().isEmpty())
			// A signature was supplied but could not be fully modeled; the three-state contract on getSuppliedInputSignature
			// distinguishes this from "none supplied".
			printer.printRecord(buildAttributeColumnValues(function, null, "supplied", "UNMODELED"));
	}

	/**
	 * Emits one {@code tensor_specs.csv} row per parameter of the given signature, tagging each with {@code source} and pairing it
	 * position-wise with the function's non-{@code self} parameters for the {@code param index} join key. A signature entry beyond the
	 * declared non-{@code self} parameter count (a parameter-count mismatch) gets a {@code null} index rather than failing the row.
	 *
	 * @param printer The {@code tensor_specs.csv} printer.
	 * @param function The function the signature belongs to.
	 * @param parameters The function's non-{@code self} parameters in declaration order.
	 * @param signature The signature whose per-parameter rows to emit.
	 * @param source The source tag ({@code "inferred"} or {@code "supplied"}).
	 * @throws IOException If a record cannot be written.
	 */
	private static void printSignatureRows(CSVPrinter printer, Function function, List<Parameter> parameters, InputSignature signature,
			String source) throws IOException {
		var specs = signature.getParameterSpecs();

		for (int i = 0; i < specs.size(); i++) {
			Integer index = i < parameters.size() ? parameters.get(i).getIndex() : null;
			printer.printRecord(buildAttributeColumnValues(function, index, source, specs.get(i).dtype(), specs.get(i).shape()));
		}
	}

	/**
	 * Emits one {@code parameters.csv} row per non-{@code self} parameter (#780), carrying its inferred tensor type(s) rendered so each
	 * dimension's raw class (a static constant, an unresolved-but-fixed size, or a genuinely symbolic axis) is visible without a FINE-level
	 * provenance run, where an {@code input_signature} entry would collapse them to a wildcard. The {@code tensor types} column holds the
	 * direct types and {@code container element types} the per-position element types of a sequence container. The same information at
	 * one-row-per-dimension grain is in {@code parameter_dimensions.csv} (see {@link #printParameterDimensions}). Reads the cached analysis
	 * without recomputing, so it leaves the function's status untouched.
	 *
	 * @param printer The {@code parameters.csv} printer.
	 * @param function The function whose parameters to emit.
	 * @throws IOException If a record cannot be written.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/780">Issue 780</a>
	 */
	private static void printParameters(CSVPrinter printer, Function function) throws IOException {
		for (Parameter parameter : function.getParameters()) {
			if (parameter.isSelf())
				continue;

			printer.printRecord(buildAttributeColumnValues(function, parameter.getIndex(), parameter.getName(), parameter.isTensor(),
					parameter.getTensorClassificationBasis(), parameter.isTensorContainer(), parameter.getRenderedTensorTypes(),
					parameter.getRenderedContainerElementTypes()));
		}
	}

	/**
	 * Emits the raw inferred tensor lattice at per-parameter, per-dimension granularity into {@code parameter_dimensions.csv} (#780), so a
	 * wildcard dimension's cause (a static constant, an unresolved-but-fixed size, or a genuinely symbolic axis) is visible without a
	 * FINE-level provenance run. There is one row per dimension of each inferred {@link Parameter}'s {@code TensorType}s; a parameter
	 * carrying no inferred tensor type produces no rows. The parameter-grained view (one row per parameter, the type rendered) is in
	 * {@code parameters.csv} (see {@link #printParameters}). Reads the cached analysis without recomputing, so it leaves the function's
	 * status untouched.
	 *
	 * @param printer The {@code parameter_dimensions.csv} printer.
	 * @param function The function whose parameters' tensor lattice to emit.
	 * @throws IOException If a record cannot be written.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/780">Issue 780</a>
	 */
	private static void printParameterDimensions(CSVPrinter printer, Function function) throws IOException {
		for (Parameter parameter : function.getParameters()) {
			if (parameter.isSelf())
				continue;

			for (TensorTypeDimensionRow row : parameter.getTensorTypeDiagnostics())
				printer.printRecord(buildAttributeColumnValues(function, parameter.getIndex(), parameter.getName(),
						parameter.isTensorContainer(), row.containerPosition(), row.typeOrdinal(), row.rank(), row.dimIndex(),
						row.dimClass(), row.dtype(), row.dtypeTop()));
		}
	}

	private static void printFunction(CSVPrinter printer, Function function) throws IOException, CoreException {
		Object[] initialColumnValues = buildAttributeColumnValues(function, function.getMethodReference(), function.getDeclaringClass(),
				function.isMethod(), function.getNumberOfParameters(), function.getHasTensorParameter(),
				function.getHasPrimitiveParameter(), function.isHybrid(), function.getHasPythonSideEffects(), function.isRecursive(),
				function.getHasTensorComputation(), function.getHasEagerOnlyCalls(), function.getHasNumpyCallsOnParameters(),
				function.getHasInvalidNameArguments(), function.getHasUnresolvedStaticallyReadAxes(), function.getHasStaleVariableReads(),
				function.getHasTensorParameterIteration(), function.getHasKerasSymbolicArguments(), function.getCallerCovered());

		for (Object columnValue : initialColumnValues)
			printer.print(columnValue);

		HybridizationParameters hybridizationParameters = function.getHybridizationParameters();

		printer.print(hybridizationParameters == null ? null : hybridizationParameters.hasAutoGraphParam());
		printer.print(hybridizationParameters == null ? null : hybridizationParameters.hasExperimentalAutographOptionsParam());
		printer.print(hybridizationParameters == null ? null : hybridizationParameters.hasExperimentalFollowTypeHintsParam());
		printer.print(hybridizationParameters == null ? null : hybridizationParameters.hasExperimentalImplementsParam());
		printer.print(hybridizationParameters == null ? null : hybridizationParameters.hasFuncParam());
		printer.print(hybridizationParameters == null ? null : hybridizationParameters.hasInputSignatureParam());
		printer.print(hybridizationParameters == null ? null
				: hybridizationParameters.getSuppliedInputSignature().map(s -> s.toTensorSpecList("tf.")).orElse(null));
		printer.print(hybridizationParameters == null ? null : hybridizationParameters.hasJitCompileParam());
		printer.print(hybridizationParameters == null ? null : hybridizationParameters.hasReduceRetracingParam());

		/*
		 * The inferred signature the refactoring computed for this function, how it relates to an explicitly supplied one, and—when no
		 * signature was inferred—why. All read the memoized inference result without recomputing, so they leave the status untouched. When
		 * the refactoring did not run inference on a function, all three are blank. When it did, exactly one of the inferred-content and
		 * absence-reason columns is populated: the content when a signature was inferred, the reason when inference was blocked. (The
		 * inferred-content column is thus blank both when inference never ran and when it ran but was blocked.)
		 */
		printer.print(function.getInferredInputSignature().map(s -> s.toTensorSpecList("tf.")).orElse(null));
		printer.print(hybridizationParameters == null ? null
				: hybridizationParameters.getSuppliedInputSignature()
						.flatMap(supplied -> function.getInferredInputSignature().map(supplied::relate)).orElse(null));
		printer.print(function.getInferredInputSignatureAbsenceReason().orElse(null));

		printer.print(function.getRefactoring());
		printer.print(function.getPassingPrecondition());
		printer.print(function.getStatus().isOK() ? 0 : function.getStatus().getEntryWithHighestSeverity().getSeverity());

		// Appended last, rather than beside `tensor computation`, so that the earlier columns keep their positions for positional readers.
		printer.print(function.isTensorComputationUnresolved());

		// end the record.
		printer.println();
	}

	private static IProject[] getSelectedPythonProjectsFromEvent(ExecutionEvent event) throws CoreException, ExecutionException {
		Set<IProject> ret = new LinkedHashSet<>();
		IStructuredSelection selection = getCurrentStructuredSelectionChecked(event);

		for (Object obj : selection) {
			IProject project = getProject(obj);

			if (project != null) {
				IProjectNature nature = project.getNature(PYTHON_NATURE_ID);

				if (nature != null)
					// We have a Python project.
					ret.add(project);
			}
		}

		return ret.toArray(IProject[]::new);
	}

	/**
	 * Return the current structured selection.
	 *
	 * @param event The execution event that contains the application context.
	 * @return The current IStructuredSelection.Will not return <code>null</code>.
	 * @throws ExecutionException If the current selection variable is not found.
	 */
	private static IStructuredSelection getCurrentStructuredSelectionChecked(ExecutionEvent event) throws ExecutionException {
		ISelection selection = HandlerUtil.getCurrentSelectionChecked(event);

		if (selection instanceof IStructuredSelection)
			return (IStructuredSelection) selection;

		throw new ExecutionException("Incorrect type for " //$NON-NLS-1$
				+ ISources.ACTIVE_CURRENT_SELECTION_NAME + " found while executing " //$NON-NLS-1$
				+ event.getCommand().getId() + ", expected " + IStructuredSelection.class.getName() //$NON-NLS-1$
				+ " found " + selection.getClass()); //$NON-NLS-1$
	}

	private static IProject getProject(Object obj) {
		if (obj instanceof PythonSourceFolder) {
			PythonSourceFolder folder = (PythonSourceFolder) obj;
			IResource actualObject = folder.getActualObject();
			return actualObject.getProject();
		}

		if (obj instanceof IProject) {
			IProject project = (IProject) obj;
			return project;
		}

		return null;
	}

	public boolean getAlwaysCheckPythonSideEffects() {
		return alwaysCheckPythonSideEffects;
	}

	public boolean getAlwaysCheckRecusion() {
		return alwaysCheckRecursion;
	}

	public boolean getAlwaysCheckTensorComputation() {
		return alwaysCheckTensorComputation;
	}

	public boolean getAlwaysCheckEagerOnlyCalls() {
		return alwaysCheckEagerOnlyCalls;
	}

	public boolean getAlwaysCheckNumpyCalls() {
		return alwaysCheckNumpyCalls;
	}

	public boolean getAlwaysCheckStaticShapeReads() {
		return alwaysCheckStaticShapeReads;
	}

	public boolean getAlwaysCheckStaleVariableReads() {
		return alwaysCheckStaleVariableReads;
	}

	public boolean getAlwaysCheckTensorIteration() {
		return alwaysCheckTensorIteration;
	}

	public boolean getAlwaysCheckKerasSymbolicArguments() {
		return alwaysCheckKerasSymbolicArguments;
	}

	public boolean getSkipScriptsOutsidePythonPath() {
		return skipScriptsOutsidePythonPath;
	}

	public boolean getProcessFunctionsInParallel() {
		return this.processFunctionsInParallel;
	}

	public boolean getUseTestEntrypoints() {
		return this.useTestEntrypoints;
	}

	public boolean getAlwaysFollowTypeHints() {
		return alwaysFollowTypeHints;
	}

	public boolean getUseSpeculativeAnalysis() {
		return this.useSpeculativeAnalysis;
	}

	public boolean getInferInputSignatures() {
		return this.inferInputSignatures;
	}

	/**
	 * Returns the targeted k-CFA depth for the given project: the {@code targetedCfaDepth} entry of the nearest {@code eval.properties}
	 * file (searched from the project's location upward) when present and a positive integer, otherwise the global
	 * {@link #targetedCfaDepth} (the {@code edu.cuny.hunter.hybridize.eval.targetedCfaDepth} system property, or
	 * {@link HybridizeFunctionRefactoringProcessor#DEFAULT_TARGETED_CFA_DEPTH}). A missing file or entry, a non-positive or malformed
	 * value, or a read failure falls back to the global depth. Mirrors how the Java 8 stream-refactoring evaluator reads its per-project
	 * analysis depth from {@code eval.properties}.
	 *
	 * @param project The project being evaluated.
	 * @return The targeted k-CFA depth for the project.
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/600">Issue 600</a>
	 */
	private int getTargetedCfaDepth(IProject project) {
		IPath location = project.getLocation();
		File file = location == null ? null : this.findEvaluationPropertiesFile(location.toFile());

		if (file != null && file.exists())
			try (Reader reader = new FileReader(file, StandardCharsets.UTF_8)) {
				Properties properties = new Properties();
				properties.load(reader);
				String value = properties.getProperty(TARGETED_CFA_DEPTH_PROPERTY_KEY);

				if (value != null)
					try {
						int depth = Integer.parseInt(value.trim());

						if (depth >= 1) {
							LOG.info("Using eval.properties targeted CFA depth: " + depth + ".");
							return depth;
						}

						LOG.warn("Ignoring non-positive eval.properties targeted CFA depth: " + depth + ". Using " + this.targetedCfaDepth
								+ ".");
					} catch (NumberFormatException e) {
						LOG.warn("Ignoring malformed eval.properties targeted CFA depth: " + value.trim() + ". Using "
								+ this.targetedCfaDepth + ".", e);
					}
			} catch (IOException e) {
				LOG.warn("Could not read " + file + " for the targeted CFA depth. Using " + this.targetedCfaDepth + ".", e);
			}

		return this.targetedCfaDepth;
	}
}
