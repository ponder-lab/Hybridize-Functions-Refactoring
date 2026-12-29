package edu.cuny.hunter.hybridize.core.utils;

import static edu.cuny.hunter.hybridize.core.analysis.Util.getSelection;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.stream.Collectors.toList;
import static org.eclipse.core.runtime.Platform.getLog;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.concurrent.TimeUnit;
import java.util.function.ToIntFunction;
import java.util.stream.Collectors;

import org.eclipse.core.commands.ExecutionException;
import org.eclipse.core.resources.IContainer;
import org.eclipse.core.resources.IFile;
import org.eclipse.core.resources.IProject;
import org.eclipse.core.resources.IProjectNature;
import org.eclipse.core.resources.IResource;
import org.eclipse.core.runtime.CoreException;
import org.eclipse.core.runtime.ILog;
import org.eclipse.core.runtime.IPath;
import org.eclipse.core.runtime.IProgressMonitor;
import org.eclipse.core.runtime.SubMonitor;
import org.eclipse.jface.text.BadLocationException;
import org.eclipse.jface.text.Document;
import org.eclipse.jface.text.IDocument;
import org.eclipse.ltk.core.refactoring.Refactoring;
import org.eclipse.ltk.core.refactoring.participants.ProcessorBasedRefactoring;
import org.python.pydev.core.IPythonNature;
import org.python.pydev.core.MisconfigurationException;
import org.python.pydev.core.docutils.PySelection;
import org.python.pydev.navigator.elements.IWrappedResource;
import org.python.pydev.navigator.elements.PythonFile;
import org.python.pydev.navigator.elements.PythonNode;
import org.python.pydev.navigator.elements.PythonSourceFolder;
import org.python.pydev.parser.PyParser;
import org.python.pydev.parser.PyParser.ParserInfo;
import org.python.pydev.parser.jython.SimpleNode;
import org.python.pydev.parser.jython.ast.Call;
import org.python.pydev.parser.jython.ast.ClassDef;
import org.python.pydev.parser.jython.ast.FunctionDef;
import org.python.pydev.parser.jython.ast.VisitorBase;
import org.python.pydev.parser.jython.ast.decoratorsType;
import org.python.pydev.parser.visitors.NodeUtils;
import org.python.pydev.parser.visitors.scope.ASTEntry;
import org.python.pydev.parser.visitors.scope.EasyASTIteratorVisitor;
import org.python.pydev.plugin.nature.PythonNature;
import org.python.pydev.shared_core.parsing.BaseParser.ParseOutput;

import edu.cuny.hunter.hybridize.core.analysis.AmbiguousDeclaringModuleException;
import edu.cuny.hunter.hybridize.core.analysis.FunctionDefinition;
import edu.cuny.hunter.hybridize.core.analysis.FunctionExtractor;
import edu.cuny.hunter.hybridize.core.analysis.NoDeclaringModuleException;
import edu.cuny.hunter.hybridize.core.analysis.NoTextSelectionException;
import edu.cuny.hunter.hybridize.core.refactorings.HybridizeFunctionRefactoringProcessor;

public class Util {

	private static final ILog LOG = getLog(Util.class);

	public static Refactoring createRefactoring(Set<FunctionDefinition> functionDefinitions) {
		return new ProcessorBasedRefactoring(new HybridizeFunctionRefactoringProcessor(functionDefinitions));
	}

	public static HybridizeFunctionRefactoringProcessor createHybridizeFunctionRefactoring(IProject[] projects,
			boolean alwaysCheckPythonSideEffects, boolean processFunctionsInParallel, boolean alwaysCheckRecusion,
			boolean useTestEntryPoints, boolean alwaysFollowTypeHints, boolean useSpeculativeAnalysis)
			throws ExecutionException, CoreException, IOException {
		return createHybridizeFunctionRefactoring(projects, alwaysCheckPythonSideEffects, processFunctionsInParallel, alwaysCheckRecusion,
				useTestEntryPoints, alwaysFollowTypeHints, useSpeculativeAnalysis, false);
	}

	public static HybridizeFunctionRefactoringProcessor createHybridizeFunctionRefactoring(IProject[] projects,
			boolean alwaysCheckPythonSideEffects, boolean processFunctionsInParallel, boolean alwaysCheckRecusion,
			boolean useTestEntryPoints, boolean alwaysFollowTypeHints, boolean useSpeculativeAnalysis, boolean inferInputSignatures)
			throws ExecutionException, CoreException, IOException {
		Set<FunctionDefinition> functionDefinitions = getFunctionDefinitions(Arrays.asList(projects));
		return new HybridizeFunctionRefactoringProcessor(functionDefinitions, alwaysCheckPythonSideEffects, processFunctionsInParallel,
				alwaysCheckRecusion, useTestEntryPoints, alwaysFollowTypeHints, useSpeculativeAnalysis, inferInputSignatures);
	}

	public static Set<FunctionDefinition> getFunctionDefinitions(Iterable<?> iterable)
			throws ExecutionException, CoreException, IOException {
		Set<FunctionDefinition> ret = new HashSet<>();

		for (Object obj : iterable) {
			IResource resource = toResource(obj);

			if (resource == null)
				continue;

			// A class or function the explorer names stands for the functions within it, not for its whole file (#1414).
			if (obj instanceof PythonNode pythonNode && resource instanceof IFile file && pythonNode.entry != null
					&& pythonNode.entry.getAstThis() != null && pythonNode.entry.getAstThis().node != null)
				ret.addAll(getFunctionDefinitionsWithin(file, pythonNode.entry.getAstThis().node.beginLine));
			else
				ret.addAll(getFunctionDefinitions(resource));
		}

		return ret;
	}

	/**
	 * Returns the {@link FunctionDefinition}s under the given resource, resolved without the UI navigator. A file yields itself if it is
	 * Python; a folder yields its Python files; a project yields the Python files under its (project-local) source folders. Each file is
	 * parsed directly, so this works headlessly (e.g., the evaluator) as well as in the IDE.
	 *
	 * @param resource The resource (project, folder, or file) to search.
	 * @return The {@link FunctionDefinition}s found under the resource.
	 */
	public static Set<FunctionDefinition> getFunctionDefinitions(IResource resource) throws ExecutionException, CoreException, IOException {
		Set<FunctionDefinition> ret = new HashSet<>();

		for (IFile file : getPythonSourceFiles(resource))
			ret.addAll(extractFunctionDefinitions(file));

		return ret;
	}

	/**
	 * Returns the {@link FunctionDefinition}s of the given Python file that the lines {@code firstLine} through {@code lastLine} select, as
	 * a Python editor's cursor or text selection does (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1414): the
	 * innermost function whose definition, decorators included, encloses those lines; otherwise every function they overlap; otherwise,
	 * when they touch no function, every function in the file. The file is parsed as saved.
	 *
	 * @param file The Python file.
	 * @param firstLine The first selected line, 1-based as the parser numbers lines.
	 * @param lastLine The last selected line, 1-based, no less than {@code firstLine}.
	 * @return The selected {@link FunctionDefinition}s.
	 */
	public static Set<FunctionDefinition> getFunctionDefinitions(IFile file, int firstLine, int lastLine)
			throws ExecutionException, CoreException, IOException {
		Set<FunctionDefinition> all = extractFunctionDefinitions(file);

		if (all.isEmpty())
			return all;

		Map<SimpleNode, Integer> lastLines = getLastLines(all);
		ToIntFunction<FunctionDefinition> start = f -> getFirstLine(f.getFunctionDef());
		ToIntFunction<FunctionDefinition> end = f -> Math.max(start.applyAsInt(f), lastLines.getOrDefault(f.getFunctionDef(), 0));

		Optional<FunctionDefinition> innermost = all.stream().filter(f -> start.applyAsInt(f) <= firstLine && lastLine <= end.applyAsInt(f))
				.max(Comparator.comparingInt(start));

		if (innermost.isPresent())
			return Set.of(innermost.get());

		Set<FunctionDefinition> overlapped = all.stream().filter(f -> start.applyAsInt(f) <= lastLine && firstLine <= end.applyAsInt(f))
				.collect(Collectors.toSet());

		return overlapped.isEmpty() ? all : overlapped;
	}

	/**
	 * Returns the {@link FunctionDefinition}s of the given Python file that lie within the class or function whose header starts at the
	 * given line, as an explorer selection of that class or function names them
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1414): a function and the functions nested in it, or a class's
	 * methods. The file is parsed as saved.
	 *
	 * @param file The Python file.
	 * @param line The line of the class's or function's header ({@code class} or {@code def}), 1-based as the parser numbers lines.
	 * @return The {@link FunctionDefinition}s within that class or function, or none if no class or function starts there.
	 */
	public static Set<FunctionDefinition> getFunctionDefinitionsWithin(IFile file, int line)
			throws ExecutionException, CoreException, IOException {
		Set<FunctionDefinition> all = extractFunctionDefinitions(file);

		if (all.isEmpty())
			return all;

		Map<SimpleNode, Integer> lastLines = getLastLines(all);

		// The outermost class or function whose header is on the line, with its decorators.
		Optional<SimpleNode> selected = lastLines.keySet().stream().filter(n -> n.beginLine == line)
				.max(Comparator.comparingInt(lastLines::get));

		if (selected.isEmpty())
			return Set.of();

		int first = getFirstLine(selected.get());
		int last = lastLines.get(selected.get());

		// A definition that starts inside the selected one lies within it, so its own last line, which may count trailing comments, is not
		// needed.
		return all.stream().filter(f -> first <= getFirstLine(f.getFunctionDef()) && getFirstLine(f.getFunctionDef()) <= last)
				.collect(Collectors.toSet());
	}

	/**
	 * Returns the last line of each class and function in the module the given definitions share.
	 *
	 * @param definitions Definitions from one parse, so they share its module, whose walk gives each class's and function's last line.
	 * @return Each class's and function's last line, 1-based, keyed by its node's identity.
	 */
	private static Map<SimpleNode, Integer> getLastLines(Set<FunctionDefinition> definitions) {
		Map<SimpleNode, Integer> ret = new IdentityHashMap<>();
		Iterator<ASTEntry> entries = EasyASTIteratorVisitor.create(definitions.iterator().next().getContainingModule())
				.getClassesAndMethodsIterator();

		while (entries.hasNext()) {
			ASTEntry entry = entries.next();
			ret.put(entry.node, entry.endLine);
		}

		return ret;
	}

	/**
	 * Returns the first line of the given class's or function's definition: its first decorator's, or else its header's.
	 *
	 * @param node The class or function.
	 * @return The first line of its definition, 1-based.
	 */
	private static int getFirstLine(SimpleNode node) {
		int ret = node.beginLine;
		decoratorsType[] decorators = node instanceof FunctionDef def ? def.decs : node instanceof ClassDef classDef ? classDef.decs : null;

		if (decorators != null)
			for (decoratorsType decorator : decorators)
				if (decorator != null && decorator.beginLine > 0)
					ret = Math.min(ret, decorator.beginLine);

		return ret;
	}

	/**
	 * Unwraps the given selection element to its underlying {@link IResource}. Accepts raw resources, PyDev navigator elements (which wrap
	 * a resource), and a {@link PythonNode} (whose containing file is used; its lines narrow the functions taken from that file).
	 *
	 * @param obj The selection element.
	 * @return The underlying resource, or {@code null} if the element does not correspond to one.
	 */
	private static IResource toResource(Object obj) {
		if (obj instanceof IResource resource)
			return resource;

		Object element = obj instanceof PythonNode pythonNode ? pythonNode.getPythonFile() : obj;

		if (element instanceof IWrappedResource wrapped && wrapped.getActualObject() instanceof IResource resource)
			return resource;

		return null;
	}

	/**
	 * Returns the Python source files reachable from the given resource. For a project, only the (project-local) source folders are walked,
	 * mirroring the navigator, which resolves source folders from the same nature source-path set.
	 *
	 * @param resource The resource (project, folder, or file) to search.
	 * @return The Python source files.
	 */
	private static Set<IFile> getPythonSourceFiles(IResource resource) throws CoreException {
		Set<IFile> ret = new LinkedHashSet<>();

		if (resource instanceof IFile file) {
			if (isPythonFile(file))
				ret.add(file);
		} else if (resource instanceof IProject project && project.isOpen()) {
			PythonNature nature = PythonNature.getPythonNature(project);

			if (nature != null)
				for (IResource sourceFolder : nature.getPythonPathNature().getProjectSourcePathFolderSet())
					collectPythonFiles(sourceFolder, ret);
		} else if (resource instanceof IContainer container)
			collectPythonFiles(container, ret);

		return ret;
	}

	private static void collectPythonFiles(IResource resource, Set<IFile> out) throws CoreException {
		if (resource instanceof IFile file) {
			if (isPythonFile(file))
				out.add(file);
		} else if (resource instanceof IContainer container && container.isAccessible())
			for (IResource member : container.members())
				collectPythonFiles(member, out);
	}

	private static boolean isPythonFile(IFile file) {
		return "py".equalsIgnoreCase(file.getFileExtension());
	}

	/**
	 * How long {@link #getCalls(IResource, IProgressMonitor)} waits for PyDev to restore the modules of each project it collects calls
	 * from, in milliseconds. The evaluator waits as long for each project it evaluates before looking anything up.
	 */
	public static final long AST_MANAGER_TIMEOUT = 60_000;

	/**
	 * How often {@link #waitForAstManager(PythonNature, long)} checks whether PyDev has restored a project's modules, in milliseconds.
	 */
	private static final long AST_MANAGER_POLL_INTERVAL = 100;

	/**
	 * Resolves the target of a call expression to its fully qualified name. This is a seam for tests, which supply a resolver that fails as
	 * PyDev's may; {@link #getCalls(IResource, IProgressMonitor)}, which resolves with PyDev, is the production entry point.
	 */
	@FunctionalInterface
	public interface CallResolver {

		/**
		 * Returns the fully qualified name of the given call's target.
		 *
		 * @param call The call expression whose target to resolve.
		 * @param moduleName The name of the module containing the call.
		 * @param file The file containing the module.
		 * @param selection The selection of the expression called.
		 * @param nature The nature of the file's project.
		 * @param monitor The progress monitor to use.
		 * @return The fully qualified name of the call's target.
		 * @throws BadLocationException On a parsing error.
		 * @throws AmbiguousDeclaringModuleException If the target's declaring module is ambiguous.
		 * @throws NoDeclaringModuleException If the target's declaring module can't be found.
		 */
		String resolve(Call call, String moduleName, File file, PySelection selection, IPythonNature nature, IProgressMonitor monitor)
				throws BadLocationException, AmbiguousDeclaringModuleException, NoDeclaringModuleException;
	}

	/**
	 * The call expressions collected under a resource, with the count of each outcome of resolving their targets.
	 *
	 * @param calls The resolved call expressions, keyed by their targets' fully qualified names, in order. Each name maps to the source
	 *        text of the expressions called, without their arguments.
	 * @param resolved The number of call expressions whose targets were resolved, each of which is in {@code calls}.
	 * @param unresolved The number of call expressions whose targets couldn't be resolved, e.g., since their declaring modules are
	 *        ambiguous or can't be found.
	 * @param skippedOnError The number of call expressions left out since their resolution threw a {@link RuntimeException} or a
	 *        {@link StackOverflowError}.
	 * @param astManagerWait The outcome of waiting, before collecting, for PyDev to restore the modules of the projects holding the files
	 *        collected from: they're ready iff every project's are, and the time waited is the sum. It's empty if there's no Python file to
	 *        collect from, so nothing was waited for.
	 */
	public record CollectedCalls(Map<String, Set<String>> calls, int resolved, int unresolved, int skippedOnError,
			Optional<AstManagerWait> astManagerWait) {
	}

	/**
	 * The outcome of waiting for PyDev to restore a project's modules.
	 *
	 * @param ready True iff the modules were restored when the wait ended.
	 * @param elapsedMillis How long the wait lasted, in milliseconds.
	 */
	public record AstManagerWait(boolean ready, long elapsedMillis) {

		/** The outcome for a project that wasn't waited for. */
		public static final AstManagerWait NOT_WAITED = new AstManagerWait(false, 0);

		/**
		 * Returns the outcome of this wait followed by the given later one: the modules are ready as the later wait found them, and the
		 * time waited is both waits'.
		 *
		 * @param later The wait that came after this one.
		 * @return The outcome of both waits.
		 */
		public AstManagerWait then(AstManagerWait later) {
			return new AstManagerWait(later.ready(), this.elapsedMillis() + later.elapsedMillis());
		}
	}

	/**
	 * The running count of each outcome of resolving the targets of call expressions.
	 */
	private static final class CallCounts {

		/** The number of call expressions whose targets were resolved. */
		int resolved;

		/** The number of call expressions whose targets couldn't be resolved. */
		int unresolved;

		/** The number of call expressions left out since their resolution threw an error. */
		int skippedOnError;
	}

	/**
	 * Returns the call expressions under the given resource whose targets PyDev resolves, keyed by each target's fully qualified name, as
	 * {@link edu.cuny.hunter.hybridize.core.analysis.Util#getFullyQualifiedName(SimpleNode, String, File, PySelection, IPythonNature, IProgressMonitor)}
	 * spells it. Each name maps to the source text of the expressions called, without their arguments. The resource's Python files are
	 * found as {@link #getFunctionDefinitions(IResource)} finds them, without the UI navigator, so this works headlessly (e.g., the
	 * evaluator) as well as in the IDE. Every call expression of each file is visited, including those at module level. A call whose target
	 * can't be resolved, including one whose resolution fails inside PyDev, is left out, logged, and counted.
	 *
	 * @param resource The resource (project, folder, or file) to search.
	 * @param monitor The progress monitor to use.
	 * @return The resolved call expressions, keyed by their targets' fully qualified names, in order, with the count of each outcome.
	 * @throws ExecutionException If a file can't be parsed or its calls can't be visited.
	 * @throws CoreException If a file or folder can't be read.
	 * @throws IOException If a file's contents can't be read.
	 */
	public static CollectedCalls getCalls(IResource resource, IProgressMonitor monitor)
			throws ExecutionException, CoreException, IOException {
		return getCalls(resource, edu.cuny.hunter.hybridize.core.analysis.Util::getFullyQualifiedName, monitor);
	}

	/**
	 * Returns the call expressions under the given resource whose targets the given resolver resolves, as
	 * {@link #getCalls(IResource, IProgressMonitor)} does with PyDev's resolution. Before collecting, it waits, up to a bound, for PyDev to
	 * restore the modules of each project holding the files, since PyDev restores them in a job of its own and its resolution fails without
	 * them.
	 *
	 * @param resource The resource (project, folder, or file) to search.
	 * @param resolver The resolver of each call's target.
	 * @param monitor The progress monitor to use.
	 * @return The resolved call expressions, keyed by their targets' fully qualified names, in order, with the count of each outcome.
	 * @throws ExecutionException If a file can't be parsed or its calls can't be visited.
	 * @throws CoreException If a file or folder can't be read.
	 * @throws IOException If a file's contents can't be read.
	 */
	public static CollectedCalls getCalls(IResource resource, CallResolver resolver, IProgressMonitor monitor)
			throws ExecutionException, CoreException, IOException {
		Set<IFile> pythonFiles = getPythonSourceFiles(resource);
		SubMonitor progress = SubMonitor.convert(monitor, "Collecting calls.", pythonFiles.size());
		Map<String, Set<String>> ret = new TreeMap<>();
		CallCounts counts = new CallCounts();

		// A cheap guard: the evaluator already waits for each project it evaluates before looking anything up.
		List<PythonNature> natures = pythonFiles.stream().map(Util::getPythonNature).filter(Objects::nonNull).distinct().toList();
		boolean ready = true;
		long elapsedMillis = 0;

		for (PythonNature nature : natures) {
			AstManagerWait wait = waitForAstManager(nature, AST_MANAGER_TIMEOUT);
			ready &= wait.ready();
			elapsedMillis += wait.elapsedMillis();
		}

		Optional<AstManagerWait> astManagerWait = natures.isEmpty() ? Optional.empty()
				: Optional.of(new AstManagerWait(ready, elapsedMillis));

		for (IFile pythonFile : pythonFiles)
			collectCalls(pythonFile, resolver, ret, counts, progress.split(1));

		return new CollectedCalls(ret, counts.resolved, counts.unresolved, counts.skippedOnError, astManagerWait);
	}

	/**
	 * Waits, up to the given time, for PyDev to restore the modules of the given nature's project. PyDev restores them in a job of its own
	 * once the nature is created or its paths change, and its definition lookups fail until it's done. If the modules still aren't restored
	 * when the wait ends, whether by timing out or by an interrupt, it's logged.
	 *
	 * @param nature The nature whose modules to wait for.
	 * @param timeout How long to wait, in milliseconds.
	 * @return Whether the nature's modules are restored, and how long the wait lasted.
	 */
	public static AstManagerWait waitForAstManager(PythonNature nature, long timeout) {
		long start = System.nanoTime();
		long timeoutNanos = TimeUnit.MILLISECONDS.toNanos(timeout);

		try {
			while (nature.getAstManager() == null && System.nanoTime() - start < timeoutNanos)
				Thread.sleep(AST_MANAGER_POLL_INTERVAL);
		} catch (InterruptedException _) {
			Thread.currentThread().interrupt();
		}

		boolean ready = nature.getAstManager() != null;
		AstManagerWait ret = new AstManagerWait(ready, TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start));

		if (!ready)
			LOG.warn(String.format("PyDev hasn't restored the modules of project: %s after waiting up to %d ms; its calls may not resolve.",
					nature.getProject(), timeout));

		return ret;
	}

	/**
	 * Adds the call expressions of the given Python file whose targets the given resolver resolves to the given map, keyed by each target's
	 * fully qualified name, and counts each call's outcome in the given counts. An unresolved call is left out and logged. A call whose
	 * resolution throws a {@link RuntimeException} or a {@link StackOverflowError}, as PyDev's definition search may, is left out and
	 * logged as a warning naming the error, since the error may as well be a bug of our own, and the call is a caller missing downstream.
	 *
	 * @param pythonFile The Python file to search.
	 * @param resolver The resolver of each call's target.
	 * @param calls The map from a target's fully qualified name to the expressions that call it, to add to.
	 * @param counts The count of each outcome, to add to.
	 * @param monitor The progress monitor to use.
	 * @throws ExecutionException If the file can't be parsed or its calls can't be visited.
	 * @throws CoreException If the file can't be read.
	 * @throws IOException If the file's contents can't be read.
	 */
	private static void collectCalls(IFile pythonFile, CallResolver resolver, Map<String, Set<String>> calls, CallCounts counts,
			IProgressMonitor monitor) throws ExecutionException, CoreException, IOException {
		IDocument document = getDocument(pythonFile);
		File file = getFile(pythonFile);
		String moduleName = getModuleName(pythonFile);
		PythonNature nature = getPythonNature(pythonFile);
		SubMonitor progress = SubMonitor.convert(monitor);

		try {
			SimpleNode moduleRoot = parse(document, nature, moduleName, file);

			if (moduleRoot == null)
				return;

			moduleRoot.accept(new VisitorBase() {

				@Override
				public void traverse(SimpleNode node) throws Exception {
					node.traverse(this);
				}

				@Override
				protected Object unhandled_node(SimpleNode node) throws Exception {
					return null;
				}

				@Override
				public Object visitCall(Call call) throws Exception {
					try {
						PySelection selection = getSelection(call.func, document);
						String fqn = resolver.resolve(call, moduleName, file, selection, nature, progress.split(0));
						calls.computeIfAbsent(fqn, k -> new TreeSet<>()).add(NodeUtils.getFullRepresentationString(call.func));
						++counts.resolved;
					} catch (AmbiguousDeclaringModuleException | NoDeclaringModuleException | NoTextSelectionException
							| BadLocationException e) {
						++counts.unresolved;
						LOG.info(
								String.format("Can't determine FQN of function call expression: %s, module: %s, file: %s, and project: %s.",
										NodeUtils.getFullRepresentationString(call), moduleName, file, pythonFile.getProject()),
								e);
					} catch (RuntimeException | StackOverflowError e) {
						// A failure inside PyDev's definition search, e.g., a missing AST manager or a completion recursion, leaves
						// only this call out (issue 1360). Any other error, such as a LostPyDevAnswerError, propagates. Since a
						// RuntimeException may as well be a bug of our own, and the call is then a caller missing downstream, it's a
						// warning.
						++counts.skippedOnError;
						LOG.warn(String.format(
								"Left out function call expression: %s, module: %s, file: %s, and project: %s; skipped after %s.",
								NodeUtils.getFullRepresentationString(call), moduleName, file, pythonFile.getProject(),
								e.getClass().getName()), e);
					}

					return super.visitCall(call);
				}
			});
		} catch (Exception e) {
			LOG.error("Failed to collect function calls from: " + pythonFile + ".", e);
			throw new ExecutionException("Failed to collect function calls from: " + pythonFile + ".", e);
		}
	}

	/**
	 * Parses the given document directly, without the navigator.
	 *
	 * @param document The document to parse.
	 * @param nature The nature of the document's project.
	 * @param moduleName The name of the document's module.
	 * @param file The file holding the document.
	 * @return The module's AST root, or {@code null} if the parser produced none.
	 * @throws MisconfigurationException If the nature's grammar version can't be determined.
	 */
	private static SimpleNode parse(IDocument document, PythonNature nature, String moduleName, File file)
			throws MisconfigurationException {
		ParserInfo parserInfo = new ParserInfo(document, nature, moduleName, file);
		ParseOutput parseOutput = PyParser.reparseDocument(parserInfo);
		return parseOutput.ast instanceof SimpleNode node ? node : null;
	}

	/**
	 * Parses the given Python file directly (no navigator) and returns its {@link FunctionDefinition}s.
	 *
	 * @param pythonFile The Python file to parse.
	 * @return The {@link FunctionDefinition}s in the file.
	 */
	private static Set<FunctionDefinition> extractFunctionDefinitions(IFile pythonFile)
			throws ExecutionException, CoreException, IOException {
		Set<FunctionDefinition> ret = new HashSet<>();

		IDocument document = getDocument(pythonFile);
		File file = getFile(pythonFile);
		String moduleName = getModuleName(pythonFile);
		PythonNature nature = getPythonNature(pythonFile);

		FunctionExtractor functionExtractor = new FunctionExtractor();

		SimpleNode moduleRoot;

		try {
			moduleRoot = parse(document, nature, moduleName, file);

			if (moduleRoot == null)
				return ret;

			moduleRoot.accept(functionExtractor);
		} catch (Exception e) {
			LOG.error("Failed to extract functions from: " + pythonFile + ".", e);
			throw new ExecutionException("Failed to extract functions from: " + pythonFile + ".", e);
		}

		for (FunctionDef def : functionExtractor.getDefinitions())
			ret.add(new FunctionDefinition(def, moduleName, file, pythonFile, document, moduleRoot, nature));

		return ret;
	}

	public static String getModuleName(IFile file) {
		String fileName = file.getName();
		int separatorPos = fileName.indexOf('.');
		return separatorPos < 0 ? fileName : fileName.substring(0, separatorPos);
	}

	public static PythonNature getPythonNature(IFile file) {
		return PythonNature.getPythonNature(file.getProject());
	}

	public static IDocument getDocument(IFile file) throws CoreException, IOException {
		try (InputStream contentStream = file.getContents()) {
			byte[] bytes = contentStream.readAllBytes();
			String content = new String(bytes, UTF_8);
			return new Document(content);
		}
	}

	public static File getFile(IFile file) {
		URI uri = file.getRawLocationURI();
		return new File(uri);
	}

	private static IFile getActualFile(PythonNode pythonNode) {
		PythonFile pythonFile = pythonNode.getPythonFile();
		return pythonFile.getActualObject();
	}

	public static IDocument getDocument(PythonNode pythonNode) throws CoreException, IOException {
		IFile file = getActualFile(pythonNode);

		try (InputStream contentStream = file.getContents()) {
			byte[] bytes = contentStream.readAllBytes();
			String content = new String(bytes, UTF_8);
			return new Document(content);
		}
	}

	public static File getFile(PythonNode pythonNode) {
		IFile file = getActualFile(pythonNode);
		URI uri = file.getRawLocationURI();
		return new File(uri);
	}

	static String getFileName(PythonNode pythonNode) {
		IFile file = getActualFile(pythonNode);
		return file.getName();
	}

	public static String getModuleName(PythonNode pythonNode) {
		String fileName = getFileName(pythonNode);
		int separatorPos = fileName.indexOf('.');
		return fileName.substring(0, separatorPos);
	}

	public static IPythonNature getPythonNature(PythonNode pythonNode) {
		IProject project = getProject(pythonNode);
		PythonNature pythonNature = PythonNature.getPythonNature(project);
		return pythonNature;
	}

	private static IProject getProject(PythonNode pythonNode) {
		PythonFile pythonFile = pythonNode.getPythonFile();
		PythonSourceFolder sourceFolder = pythonFile.getSourceFolder();
		IResource resource = sourceFolder.getActualObject();
		IProject project = resource.getProject();
		return project;
	}

	public static IPath getPath(IProject project) {
		IPath path = project.getFullPath();

		if (!path.toFile().exists())
			path = project.getLocation();

		return path;
	}

	public static List<File> getPythonPath(IProject project) throws CoreException {
		IProjectNature projectNature = project.getNature(PythonNature.PYTHON_NATURE_ID);

		if (projectNature == null)
			throw new IllegalArgumentException("Can only work with PyDev projects.");

		IPythonNature pythonNature = (IPythonNature) projectNature;
		String[] pythonPath = pythonNature.getPythonPathNature().getOnlyProjectPythonPathStr(false).split("\\|");
		return Arrays.stream(pythonPath).map(File::new).collect(toList());
	}
}
