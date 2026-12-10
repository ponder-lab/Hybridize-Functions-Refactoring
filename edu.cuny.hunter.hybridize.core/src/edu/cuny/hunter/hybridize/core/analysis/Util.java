package edu.cuny.hunter.hybridize.core.analysis;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.eclipse.core.runtime.Platform.getLog;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Collection;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.BiPredicate;

import org.eclipse.core.runtime.ILog;
import org.eclipse.core.runtime.IProgressMonitor;
import org.eclipse.jface.text.BadLocationException;
import org.eclipse.jface.text.Document;
import org.eclipse.jface.text.IDocument;
import org.python.pydev.ast.codecompletion.revisited.visitors.AssignDefinition;
import org.python.pydev.ast.codecompletion.revisited.visitors.Definition;
import org.python.pydev.ast.codecompletion.shell.AbstractShell;
import org.python.pydev.ast.item_pointer.ItemPointer;
import org.python.pydev.ast.refactoring.AbstractPyRefactoring;
import org.python.pydev.ast.refactoring.HierarchyNodeModel;
import org.python.pydev.ast.refactoring.IPyRefactoring;
import org.python.pydev.ast.refactoring.RefactoringRequest;
import org.python.pydev.core.IModule;
import org.python.pydev.core.IPythonNature;
import org.python.pydev.core.docutils.PySelection;
import org.python.pydev.parser.jython.SimpleNode;
import org.python.pydev.parser.jython.ast.Assign;
import org.python.pydev.parser.jython.ast.Attribute;
import org.python.pydev.parser.jython.ast.Call;
import org.python.pydev.parser.jython.ast.ClassDef;
import org.python.pydev.parser.jython.ast.FunctionDef;
import org.python.pydev.parser.jython.ast.Name;
import org.python.pydev.parser.jython.ast.decoratorsType;
import org.python.pydev.parser.jython.ast.exprType;
import org.python.pydev.parser.visitors.NodeUtils;
import org.python.pydev.shared_core.string.CoreTextSelection;

import com.google.common.collect.Sets;
import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.ir.ssa.AstGlobalWrite;
import com.ibm.wala.cast.ir.ssa.AstLexicalAccess.Access;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.ir.ssa.AstLexicalWrite;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis;
import com.ibm.wala.cast.python.ml.analysis.TensorVariable;
import com.ibm.wala.cast.python.ml.client.CallTargets;
import com.ibm.wala.cast.python.ml.client.TensorFlowApis;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.ssa.PythonPropertyWrite;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.Iterator2Iterable;
import com.ibm.wala.util.collections.Pair;

public class Util {

	private static final ILog LOG = getLog(Util.class);

	/**
	 * Serializes PyDev's definition and class-hierarchy lookups. PyDev's source modules fill their shared token and visitor caches without
	 * synchronizing their readers, so lookups made at once from functions checked in parallel can read a partly filled cache (issue 315).
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/315">Issue 315</a>
	 */
	static final Object PYDEV_LOCK = new Object();

	/**
	 * Get the name of the module defining the entity described in the given {@link PySelection}.
	 *
	 * @param selection The {@link PySelection} in question.
	 * @param containingModName The name of the module containing the {@link PySelection}.
	 * @param containingFile The {@link File} containing the module.
	 * @param nature The {@link IPythonNature} to use.
	 * @param monitor The IProgressMonitor to use.
	 * @return The name of the module defining the given {@link PySelection}.
	 * @throws AmbiguousDeclaringModuleException On ambiguous definitions found.
	 * @throws BadLocationException On a parsing error.
	 * @throws NoDeclaringModuleException When a declaring module can't be found.
	 * @throws LostPyDevAnswerError If the lookup lost its answer to a dead PyDev completion server (issue 1121).
	 */
	public static String getDeclaringModuleName(PySelection selection, String containingModName, File containingFile, IPythonNature nature,
			IProgressMonitor monitor) throws BadLocationException, AmbiguousDeclaringModuleException, NoDeclaringModuleException {
		monitor.beginTask("Getting declaring module name.", 1);

		LOG.info(String.format("Getting declaring module name for selection: %s in line: %s, module: %s, file: %s, and project: %s.",
				selection.getSelectedText(), selection.getLineWithoutCommentsOrLiterals().strip(), containingModName, containingFile,
				nature.getProject()));

		ItemPointer[] pointers = findDefinitions(selection, containingModName, containingFile, nature, monitor);

		// Collect the potential declaring module names.
		Set<String> potentialDeclaringModuleNames = new HashSet<>();

		// for each match.
		for (ItemPointer itemPointer : pointers) {
			Definition definition = itemPointer.definition;
			LOG.info("Found definition: " + definition + ".");

			IModule module = definition.module;
			LOG.info(String.format("Found module: %s.", module));

			String moduleName = module.getName();
			LOG.info(String.format("Found module name: %s.", moduleName));

			// add it to the set of found module names.
			potentialDeclaringModuleNames.add(moduleName);
		}

		// if we found a unique module name.
		if (potentialDeclaringModuleNames.size() == 1) {
			monitor.done();

			// return the first one.
			return potentialDeclaringModuleNames.iterator().next();
		}

		// otherwise, we have an ambiguous declaring module name.
		throw new AmbiguousDeclaringModuleException(selection, containingModName, containingFile, nature,
				potentialDeclaringModuleNames.size());
	}

	/**
	 * Finds the definitions of the entity described in the given {@link PySelection}, as PyDev's definition lookup gives them: an import is
	 * followed to what it imports, and an assignment is a definition of its own.
	 *
	 * @param selection The {@link PySelection} in question.
	 * @param containingModName The name of the module containing the {@link PySelection}.
	 * @param containingFile The {@link File} containing the module.
	 * @param nature The {@link IPythonNature} to use.
	 * @param monitor The IProgressMonitor to use.
	 * @return The definitions found, at least one.
	 * @throws BadLocationException On a parsing error.
	 * @throws NoDeclaringModuleException When no definition is found.
	 * @throws LostPyDevAnswerError If the lookup lost its answer to a dead PyDev completion server (issue 1121).
	 */
	private static ItemPointer[] findDefinitions(PySelection selection, String containingModName, File containingFile, IPythonNature nature,
			IProgressMonitor monitor) throws BadLocationException, NoDeclaringModuleException {
		RefactoringRequest request = new RefactoringRequest(containingFile, selection, nature);

		request.acceptTypeshed = true;
		request.moduleName = containingModName;
		request.pushMonitor(monitor);

		// When the definition can't be followed, PyDev otherwise falls back to matching the bare name against its global token index,
		// which guesses a definition by name alone. Leave such names unresolved
		// (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1121).
		request.setAdditionalInfo(RefactoringRequest.FIND_DEFINITION_IN_ADDITIONAL_INFO, false);

		IPyRefactoring pyRefactoring = AbstractPyRefactoring.getPyRefactoring();

		ItemPointer[] pointers;
		synchronized (PYDEV_LOCK) {
			// The count is per thread, and the lookup runs on this one, so a change is a request of this lookup that got no answer.
			long lostAnswers = AbstractShell.getLostAnswerCount();
			pointers = pyRefactoring.findDefinition(request);

			if (AbstractShell.getLostAnswerCount() != lostAnswers)
				throw new LostPyDevAnswerError("definition", selection.getSelectedText(), containingModName, containingFile,
						nature.getProject());
		}

		LOG.info("Found " + pointers.length + " \"pointer(s).\"");

		if (pointers.length == 0)
			throw new NoDeclaringModuleException(
					String.format("Can't find declaring module for selection: %s in line: %s, module: %s, file: %s, and project: %s.",
							selection.getSelectedText(), selection.getLineWithoutCommentsOrLiterals().strip(), containingModName,
							containingFile.getName(), nature.getProject()));

		return pointers;
	}

	/** How many assignments {@link #getBoundFullyQualifiedNames} follows from a name before it stops following them. */
	static final int MAX_ALIAS_DEPTH = 8;

	/**
	 * What {@link #getBoundFullyQualifiedNames} gives for an assignment it found but couldn't follow to what it binds: one whose value
	 * isn't a name, such as {@code functools.partial(tf.function, jit_compile=True)} or the result of another call, one that unpacks, one
	 * past {@link #MAX_ALIAS_DEPTH} assignments, and one whose value's lookup fails. A name with no definition at all isn't one: its lookup
	 * throws, as it does for its FQN.
	 */
	static final String UNFOLLOWED_BINDING = "<unfollowed>";

	/**
	 * The FQNs of what the given name may be bound to at run time. Each definition PyDev finds for it gives one or more. An assignment of
	 * another name, such as {@code function = tf.function}, gives what that name may be bound to, followed in the module making the
	 * assignment. Any other definition, such as a {@code def}, gives the FQN of the name in the module defining it, as
	 * {@link #getFullyQualifiedName(SimpleNode, String, File, PySelection, IPythonNature, IProgressMonitor)} does. A name that more than
	 * one assignment binds, as in the two branches of an {@code if}, has a definition for each. An assignment that can't be followed gives
	 * {@link #UNFOLLOWED_BINDING}.
	 *
	 * @param node The name, a {@link Name} or an {@link Attribute}.
	 * @param selection The {@link PySelection} of {@code node}.
	 * @param containingModName The name of the module containing {@code node}.
	 * @param containingFile The {@link File} containing the module.
	 * @param nature The {@link IPythonNature} to use.
	 * @param monitor The IProgressMonitor to use.
	 * @return The FQNs of what {@code node} may be bound to, at least one.
	 * @throws BadLocationException On a parsing error.
	 * @throws NoDeclaringModuleException When no definition of {@code node} is found.
	 */
	public static Set<String> getBoundFullyQualifiedNames(SimpleNode node, PySelection selection, String containingModName,
			File containingFile, IPythonNature nature, IProgressMonitor monitor) throws BadLocationException, NoDeclaringModuleException {
		Set<String> ret = new HashSet<>();
		addBoundFullyQualifiedNames(node, findDefinitions(selection, containingModName, containingFile, nature, monitor), nature, monitor,
				0, new HashSet<>(), ret);
		LOG.info("Bound FQNs of: " + NodeUtils.getFullRepresentationString(node) + " are: " + ret + ".");
		return ret;
	}

	/**
	 * Adds the FQNs of what the given definitions of a name may bind it to (see {@link #getBoundFullyQualifiedNames}). PyDev gives a name
	 * that another module assigns one of that module's assignments, so each assignment found is looked up again from its own target, in its
	 * own module, which gives every binding of the name there.
	 *
	 * @param node The name, a {@link Name} or an {@link Attribute}.
	 * @param pointers The definitions of {@code node}.
	 * @param nature The {@link IPythonNature} to use.
	 * @param monitor The IProgressMonitor to use.
	 * @param depth How many assignments have been followed to reach {@code node}.
	 * @param seen The definitions already followed, by module, line and column.
	 * @param ret The FQNs found, added to.
	 */
	private static void addBoundFullyQualifiedNames(SimpleNode node, ItemPointer[] pointers, IPythonNature nature, IProgressMonitor monitor,
			int depth, Set<String> seen, Set<String> ret) {
		for (ItemPointer pointer : pointers) {
			Definition definition = pointer.definition;
			IModule module = definition.module;
			File file = module.getFile();

			if (!(definition instanceof AssignDefinition assign)) {
				ret.add(module.getName() + "." + NodeUtils.getRepresentationString(node));
				continue;
			}

			if (file == null || depth >= MAX_ALIAS_DEPTH) {
				LOG.info("Not following assignment: " + assign + " past " + depth + " assignment(s).");
				ret.add(UNFOLLOWED_BINDING);
				continue;
			}

			if (!seen.add(getKey(assign)))
				continue;

			try {
				IDocument document = new Document(Files.readString(file.toPath(), UTF_8));
				exprType target = assign.ast instanceof Assign statement && assign.targetPos >= 0
						&& assign.targetPos < statement.targets.length ? statement.targets[assign.targetPos] : null;

				// Every binding of the name in the assignment's module, this one included.
				ItemPointer[] bindings = target instanceof Name
						? findDefinitions(getSelection(target, document), module.getName(), file, nature, monitor)
						: new ItemPointer[] { pointer };

				for (ItemPointer binding : bindings) {
					Definition bound = binding.definition;

					if (bound instanceof AssignDefinition other && !getKey(other).equals(getKey(assign)) && !seen.add(getKey(other)))
						continue; // Followed already.

					if (bound instanceof AssignDefinition other && other.unpackPos < 0
							&& (other.nodeValue instanceof Name || other.nodeValue instanceof Attribute)
							&& other.module.getFile() != null) {
						LOG.info("Following assignment: " + other + " to: " + NodeUtils.getFullRepresentationString(other.nodeValue) + ".");
						File otherFile = other.module.getFile();
						IDocument otherDocument = otherFile.equals(file) ? document
								: new Document(Files.readString(otherFile.toPath(), UTF_8));
						addBoundFullyQualifiedNames(other.nodeValue, findDefinitions(getSelection(other.nodeValue, otherDocument),
								other.module.getName(), otherFile, nature, monitor), nature, monitor, depth + 1, seen, ret);
					} else if (bound instanceof AssignDefinition other) {
						// An assignment that unpacks, or of a value other than a name, such as a call's result.
						LOG.info("Can't follow assignment: " + other + " of a value other than a name.");
						ret.add(UNFOLLOWED_BINDING);
					} else
						// A binding by a def, a class, or an import.
						ret.add(bound.module.getName() + "." + NodeUtils.getRepresentationString(node));
				}
			} catch (IOException | NoTextSelectionException | NoDeclaringModuleException | BadLocationException e) {
				LOG.info("Can't follow assignment: " + assign + ".", e);
				ret.add(UNFOLLOWED_BINDING);
			}
		}
	}

	/**
	 * A key telling the given definition apart from the other definitions of the program.
	 *
	 * @param definition A definition.
	 * @return The definition's module, line and column.
	 */
	private static String getKey(Definition definition) {
		return definition.module.getName() + ":" + definition.line + ":" + definition.col;
	}

	/**
	 * Get the FQN of the given decorator.
	 *
	 * @param decorator The {@link decoratorsType} in question.
	 * @param containingModName The name of the module where the decorator is used.
	 * @param containingFile The {@link File} where the containingModName is defined.
	 * @param containingSelection The {@link PySelection} containing the decorator.
	 * @param nature The {@link IPythonNature} to use.
	 * @param monitor The IProgressMonitor to use.
	 * @return The FQN of the given {@link decoratorsType}.
	 * @throws BadLocationException When the containing entities cannot be parsed.
	 * @throws AmbiguousDeclaringModuleException If the definition of the decorator is ambiguous.
	 * @throws NoDeclaringModuleException When a declaring module can't be found.:
	 */
	public static String getFullyQualifiedName(decoratorsType decorator, String containingModName, File containingFile,
			PySelection containingSelection, IPythonNature nature, IProgressMonitor monitor)
			throws BadLocationException, AmbiguousDeclaringModuleException, NoDeclaringModuleException {
		monitor.beginTask("Getting decorator FQN.", 3);

		exprType decoratorFunction = decorator.func;

		// A run-time generated decorator like `@prop.setter` names an attribute of a property object
		// defined in this very module, not a module-level definition anywhere. PyDev can't follow the
		// bare attribute to a definition, so the lookup would leave the decorator unresolved. Its
		// declaring module is the containing one by construction, so name it directly.
		if (isGenerated(decorator)) {
			String generatedFQN = containingModName + "." + NodeUtils.getFullRepresentationString(decoratorFunction);
			LOG.info(String.format("Generated decorator FQN is: %s.", generatedFQN));
			monitor.done();
			return generatedFQN;
		}

		String fqn = getFullyQualifiedName(decoratorFunction, containingModName, containingFile, containingSelection, nature, monitor);

		monitor.done();
		return fqn;
	}

	// FIXME: `node` is only used for logging.
	public static String getFullyQualifiedName(SimpleNode node, String containingModName, File containingFile,
			PySelection containingSelection, IPythonNature nature, IProgressMonitor monitor)
			throws BadLocationException, AmbiguousDeclaringModuleException, NoDeclaringModuleException {
		monitor.subTask("Getting declaring module name.");
		LOG.info("Getting declaring module name for SimpleNode: " + node + ".");

		String declaringModuleName = getDeclaringModuleName(containingSelection, containingModName, containingFile, nature, monitor);
		LOG.info(String.format("Found declaring module: %s.", declaringModuleName));
		monitor.worked(1);

		String representationString = NodeUtils.getRepresentationString(node);
		LOG.info(String.format("\"Representation\" of %s: %s.", node, representationString));
		monitor.worked(1);

		String fqn = declaringModuleName + "." + representationString;
		LOG.info(String.format("FQN is: %s.", fqn));

		monitor.worked(1);
		return fqn;
	}

	private Util() {
	}

	/**
	 * Returns the qualified name corresponding to the given {@link FunctionDef}.
	 *
	 * @see <a href="https://peps.python.org/pep-3155">PEP 3155</a>
	 * @param functionDef The {@link FunctionDef} in question.
	 * @return The corresponding qualified name per PEP 3155.
	 */
	public static String getQualifiedName(FunctionDef functionDef) {
		String identifier = NodeUtils.getFullRepresentationString(functionDef);
		StringBuilder ret = new StringBuilder();
		SimpleNode parentNode = functionDef.parent;

		int count = 0;

		while (parentNode instanceof ClassDef || parentNode instanceof FunctionDef) {
			String identifierParent = NodeUtils.getFullRepresentationString(parentNode);

			if (count == 0) {
				ret.append(identifierParent);
				ret.append(".");
			} else {
				ret.insert(0, ".");
				ret.insert(0, identifierParent);
			}
			count++;

			parentNode = parentNode.parent;
		}

		ret.append(identifier);

		return ret.toString();
	}

	public static PySelection getSelection(decoratorsType decorator, IDocument document) throws NoTextSelectionException {
		exprType expression = getExpressionFromFunction(decorator);
		LOG.info("Getting PySelection for exprType: " + expression + ".");
		return getSelection(expression, document);
	}

	public static PySelection getSelection(SimpleNode node, IDocument document) throws NoTextSelectionException {
		CoreTextSelection coreTextSelection = getCoreTextSelection(document, node);
		return new PySelection(document, coreTextSelection);
	}

	public static CoreTextSelection getCoreTextSelection(IDocument document, SimpleNode expression) throws NoTextSelectionException {
		int offset;

		try {
			offset = NodeUtils.getOffset(document, expression);
		} catch (RuntimeException e) {
			throw new NoTextSelectionException(expression, e);
		}

		String representationString = NodeUtils.getRepresentationString(expression);

		if (representationString == null)
			throw new NoTextSelectionException(expression);

		CoreTextSelection coreTextSelection = new CoreTextSelection(document, offset, representationString.length());
		return coreTextSelection;
	}

	/**
	 * Returns the {@link exprType} associated with the given {@link decoratorsType}'s {@code function} attribute.
	 *
	 * @param decorator The {@link decoratorsType} for which to retrieve the associated {@link exprType} from its {@code function}
	 *        attribute.
	 * @return The {@link exprType} associated with the given {@link decoratorsType}'s {@code function} attribute.
	 */
	public static exprType getExpressionFromFunction(decoratorsType decorator) {
		exprType func = decorator.func;
		return getInnerExpression(func);
	}

	private static exprType getInnerExpression(exprType expr) {
		if (expr instanceof Attribute || expr instanceof Name)
			return expr;

		if (expr instanceof Call) {
			Call call = (Call) expr;
			exprType func = call.func;
			return getInnerExpression(func);
		}

		throw new IllegalArgumentException("Can't find attribute of: " + expr + ".");
	}

	/**
	 * Returns true iff the given {@link decoratorsType} corresponds to a Python generated decorator (e.g., "setter" for properties).
	 *
	 * @param decorator The {@link decoratorsType} in question.
	 * @return True iff the given {@link decoratorsType} is generated by the run-time (e.g., a property).
	 */
	public static boolean isGenerated(decoratorsType decorator) {
		String decoratorRepresentation = NodeUtils.getRepresentationString(decorator.func);
		return decoratorRepresentation.equals("setter");
	}

	public static boolean isBuiltIn(decoratorsType decorator) {
		String decoratorRepresentation = NodeUtils.getRepresentationString(decorator.func);
		return decoratorRepresentation.equals("property");
	}

	public static boolean calls(CGNode node, MethodReference methodReference, CallGraph callGraph) {
		return calls(node, methodReference, callGraph, Sets.newHashSet());
	}

	private static boolean calls(CGNode node, MethodReference methodReference, CallGraph callGraph, Set<MethodReference> seen) {
		seen.add(node.getMethod().getReference());

		// check the callees.
		for (Iterator<CGNode> succNodes = callGraph.getSuccNodes(node); succNodes.hasNext();) {
			CGNode next = succNodes.next();
			MethodReference reference = next.getMethod().getReference();

			if (methodReference.equals(reference))
				return true;

			// otherwise, check its callees.
			if (!seen.contains(reference) && calls(next, methodReference, callGraph, seen))
				return true;
		}

		return false;
	}

	/** The WALA type name of the TensorFlow module object (what {@code import tensorflow as tf} binds). */
	static final String TENSORFLOW_MODULE_TYPE_NAME = "Ltensorflow";

	/** WALA type-name prefix for modeled TensorFlow operations, e.g. {@code Ltensorflow/functions/matmul}. */
	private static final String TENSORFLOW_FUNCTION_TYPE_NAME_PREFIX = "Ltensorflow/functions/";

	/** The TensorFlow module prefix used to recognize a call as a TensorFlow op from its fully-qualified name. */
	private static final String TENSORFLOW_FQN_PREFIX = "tensorflow.";

	/**
	 * Global-read names bound to the TensorFlow module by a module-level import ({@code import tensorflow [as tf]}), used to root an
	 * attribute chain at TensorFlow when the module global's points-to set is unavailable. See {@link #isTensorFlowModule}.
	 */
	private static final Set<String> TENSORFLOW_MODULE_GLOBAL_NAMES = Set.of("global tf", "global tensorflow");

	/**
	 * TensorFlow sub-namespaces that construct specs or protobufs rather than performing tensor computation, so a call into them does not
	 * count as a tensor op. The whole-namespace exclusion is deliberate although both namespaces also contain tensor-producing ops
	 * ({@code tf.io.parse_single_example}, {@code tf.io.decode_jpeg}): the benefit signal asks whether graph execution accelerates the
	 * function's work, and parsing or decoding input is preprocessing, typically per-element work living in {@code tf.data} pipelines that
	 * trace their map functions independently, so counting it would mislabel exactly the functions a developer would leave eager. At corpus
	 * scale the premise holds (roughly 120 builder and checkpoint references against 6 op call sites, with no observed misjudgment), and
	 * the window is double-bounded: a typed result from such an op still counts through the tensor-type branch of
	 * {@link #performsTensorFlowOp}. Should a decode-heavy function ever be wrongly declined, narrow this to a builder-name blocklist then,
	 * with the instance in hand. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/709 and
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/715.
	 */
	private static final Set<String> NON_OP_TENSORFLOW_FQN_PREFIXES = Set.of("tensorflow.train.", "tensorflow.io.");

	/** Maps each pointer key the given {@link TensorTypeAnalysis} types as a tensor to its producing-library origins (wala/ML#724). */
	public static Map<PointerKey, Set<TensorOrigin>> computeTensorTypedOrigins(TensorTypeAnalysis tensorAnalysis) {
		Map<PointerKey, Set<TensorOrigin>> origins = new HashMap<>();

		// A pointer key may appear across several (node/edge) tensor variables; union their origins.
		for (Pair<PointerKey, TensorVariable> pair : tensorAnalysis)
			origins.computeIfAbsent(pair.fst, k -> new HashSet<>()).addAll(pair.snd.getOrigins());

		return origins;
	}

	/**
	 * True iff {@code node}, transitively over its call-graph successors, performs a TensorFlow tensor op. A body instruction counts as a
	 * tensor op when it either (a) defines a tensor-typed value not produced by numpy (a numpy array is tensor-convertible, so the
	 * tensor-type analysis types it, but it is not a TensorFlow computation; the producing library is read from the analysis's origin
	 * record, wala/ML#724), which covers modeled ops, tensor operators, and layer calls while excluding numpy operators, ndarray methods,
	 * and numpy-returning calls, or (b) invokes a {@code tensorflow.*} op recognized from the IR (which additionally covers ops not modeled
	 * by the tensor-type analysis). Only user-defined bodies are scanned—a TensorFlow library node's own body is skipped, since its ops are
	 * detected at the user call site—but the traversal walks through library nodes to their successors, so user callbacks passed to
	 * higher-order TensorFlow APIs ({@code strategy.run}, {@code dataset.map}) are still reached. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/709 and #774.
	 *
	 * @param node The call-graph node to check.
	 * @param callGraph The call graph, used to follow callees transitively.
	 * @param pointerAnalysis The pointer analysis, used to resolve def, callee, and attribute-name pointer keys.
	 * @param tensorTypedKeys The tensor-typed pointer keys mapped to their producing-library origins (see
	 *        {@link #computeTensorTypedOrigins}).
	 * @return True iff a TensorFlow tensor op is reachable from {@code node}.
	 */
	public static boolean performsTensorFlowOp(CGNode node, CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		return performsTensorFlowOp(node, callGraph, pointerAnalysis, tensorTypedKeys, Sets.newHashSet());
	}

	private static boolean performsTensorFlowOp(CGNode node, CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys, Set<CGNode> seen) {
		if (!seen.add(node))
			return false;

		// Don't scan a TensorFlow library node's own body: its ops are detected at the user call site, and attributing its internal
		// IR to the analyzed function would misreport library internals as user computation.
		if (!isTensorFlowNode(node)) {
			IR ir = node.getIR();

			if (ir != null) {
				DefUse defUse = node.getDU();

				for (SSAInstruction instruction : Iterator2Iterable.make(ir.iterateNormalInstructions())) {
					// (a) The instruction defines a tensor-typed value whose origin is not numpy-only (operators, layer calls, modeled
					// ops).
					// A numpy operator, ndarray method, or numpy-returning call also defines a tensor-typed value, but its origin is numpy
					// (a numpy array is tensor-convertible, not a TensorFlow computation), so it does not count. See #774, wala/ML#724.
					if (definesTensor(node, instruction, pointerAnalysis, tensorTypedKeys))
						return true;

					// (b) The instruction invokes an unmodeled `tensorflow.*` op recognized from the IR.
					if (instruction instanceof PythonInvokeInstruction invoke && invokesTensorFlowOp(node, invoke, defUse, pointerAnalysis))
						return true;
				}
			}
		}

		// Transitively check callees, walking through TensorFlow library nodes rather than pruning them: a higher-order API
		// (`strategy.run`, `dataset.map`) invokes user callbacks whose tensor ops live behind the summary, and the successor edges
		// are per-node (context-sensitive), so the traversal reaches exactly the callbacks this function passes in.
		for (Iterator<CGNode> succNodes = callGraph.getSuccNodes(node); succNodes.hasNext();) {
			CGNode succNode = succNodes.next();

			if (performsTensorFlowOp(succNode, callGraph, pointerAnalysis, tensorTypedKeys, seen))
				return true;
		}

		return false;
	}

	/** The prefix Ariadne gives the name of a global read. */
	private static final String GLOBAL_PREFIX = "global ";

	/** The declaring-class prefix of a node for user code: a script or a function in one. */
	private static final String USER_SCRIPT_TYPE_NAME_PREFIX = "Lscript ";

	/**
	 * Python's builtin callables, other than exception types, as {@code dir(builtins)} lists them on Python 3.10, less {@code map} and
	 * {@code filter}. A call to one performs no tensor computation itself, so its lacking a call-graph target says nothing about whether
	 * the caller computes tensors. {@code map} and {@code filter} are left out because they call a function argument, which may compute
	 * tensors; {@link #KEYED_BUILTIN_NAMES} holds the ones that do so only when given {@code key=}.
	 */
	private static final Set<String> PYTHON_BUILTIN_CALLABLES = Set.of("abs", "aiter", "all", "anext", "any", "ascii", "bin", "bool",
			"breakpoint", "bytearray", "bytes", "callable", "chr", "classmethod", "compile", "complex", "copyright", "credits", "delattr",
			"dict", "dir", "divmod", "enumerate", "eval", "exec", "exit", "float", "format", "frozenset", "getattr", "globals", "hasattr",
			"hash", "help", "hex", "id", "input", "int", "isinstance", "issubclass", "iter", "len", "license", "list", "locals", "max",
			"memoryview", "min", "next", "object", "oct", "open", "ord", "pow", "print", "property", "quit", "range", "repr", "reversed",
			"round", "set", "setattr", "slice", "sorted", "staticmethod", "str", "sum", "super", "tuple", "type", "vars", "zip");

	/** Every Python builtin callable's name, the callback-taking ones included, for telling a rebinding of one from the builtin itself. */
	private static final Set<String> PYTHON_BUILTIN_NAMES = Sets.union(PYTHON_BUILTIN_CALLABLES, Set.of("map", "filter"));

	/** The builtins that call a function argument, which may compute tensors, only when it is given as {@code key=}. */
	private static final Set<String> KEYED_BUILTIN_NAMES = Set.of("max", "min", "sorted");

	/** The method through which Ariadne imports a module or builtin into a script. */
	private static final String BUILTIN_IMPORT_METHOD_NAME = "import";

	/** The type-name prefix of Ariadne's prelude objects for Python builtins. */
	static final String BUILTIN_PRELUDE_TYPE_NAME_PREFIX = "Lwala/builtin/";

	/** The module under which the engine names a Python builtin's API ({@link TensorFlowApis}), such as {@code builtins.len}. */
	private static final String BUILTINS_MODULE_NAME = "builtins";

	/** The keyword through which {@code min}, {@code max}, {@code sorted} and {@code list.sort} take a function to call. */
	private static final String KEY_KEYWORD = "key";

	/** Per call graph, the names each script binds at module scope, so a builtin's name read there can be told from a rebinding. */
	private static final Map<CallGraph, Map<String, Set<String>>> SCRIPT_BOUND_NAMES = Collections.synchronizedMap(new WeakHashMap<>());

	/**
	 * The type names of Python's builtin values whose methods perform no tensor computation (string, dictionary, list, tuple and set
	 * methods).
	 */
	private static final Set<String> PYTHON_BUILTIN_VALUE_TYPE_NAMES = Set.of("Lstring", "Ldict", "Llist", "Ltuple", "Lset");

	/**
	 * True iff {@code node}, transitively over the same nodes {@link #performsTensorFlowOp} scans, holds a call in user code whose target
	 * the call graph does not resolve and that may compute tensors. Such a call may perform a tensor computation the scan cannot see (an
	 * object built through a factory the analysis doesn't follow, a callee fetched with {@code getattr}), so a scan that finds no tensor op
	 * has not established that there is none. A call of a Python builtin, or of a method on a builtin string, dictionary, list, tuple or
	 * set, is not counted: it computes no tensors, and Ariadne leaves many of them without a target. Only user code is inspected; a library
	 * or summary node's own body is not the analyzed function's code, though its successors (user callbacks) are walked. A call whose
	 * target set is non-empty but imprecise counts as resolved, so the scan's own misses stay possible by design. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/997.
	 *
	 * @param node The call-graph node to check.
	 * @param callGraph The call graph, used to resolve each call's targets and follow callees transitively.
	 * @param pointerAnalysis The pointer analysis, used to read a method call's receiver.
	 * @return True iff a call reachable from {@code node}'s user-defined bodies has no resolved target and may compute tensors.
	 */
	public static boolean hasUnresolvedCall(CGNode node, CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis) {
		return hasUnresolvedCall(node, callGraph, pointerAnalysis, Sets.newHashSet());
	}

	private static boolean hasUnresolvedCall(CGNode node, CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis,
			Set<CGNode> seen) {
		if (!seen.add(node))
			return false;

		if (isUserCodeNode(node)) {
			IR ir = node.getIR();

			if (ir != null) {
				DefUse defUse = node.getDU();

				for (SSAInstruction instruction : Iterator2Iterable.make(ir.iterateNormalInstructions()))
					if (instruction instanceof PythonInvokeInstruction invoke
							&& (callGraph.getPossibleTargets(node, invoke.getCallSite()).isEmpty()
									&& !callsPythonBuiltin(node, invoke, defUse, callGraph, pointerAnalysis)
									|| callsRebindingOfBuiltin(node, invoke, defUse, callGraph)
									|| passesKeyFunctionToBuiltin(node, invoke, defUse, pointerAnalysis)))
						return true;
			}
		}

		for (Iterator<CGNode> succNodes = callGraph.getSuccNodes(node); succNodes.hasNext();)
			if (hasUnresolvedCall(succNodes.next(), callGraph, pointerAnalysis, seen))
				return true;

		return false;
	}

	/** True iff {@code node} is user code, a script or a function in one, rather than a library or summary node. */
	private static boolean isUserCodeNode(CGNode node) {
		return isUserCodeClass(node.getMethod().getDeclaringClass());
	}

	/**
	 * True iff {@code cls} is declared in user code, a script or a function or class in one, rather than in a library or a summary.
	 *
	 * @param cls A class.
	 * @return True iff the class is declared in user code.
	 */
	static boolean isUserCodeClass(IClass cls) {
		return cls.getName().toString().startsWith(USER_SCRIPT_TYPE_NAME_PREFIX);
	}

	/**
	 * True iff {@code invoke} calls a Python builtin by name, or a method on a value that points only to builtin strings, dictionaries,
	 * lists, tuples or sets. A call of a value produced by another call is never a builtin here: {@code getattr(tf, "op")} itself is
	 * exempt, but calling its result is not.
	 */
	private static boolean callsPythonBuiltin(CGNode node, PythonInvokeInstruction invoke, DefUse defUse, CallGraph callGraph,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		SSAInstruction def = defUse.getDef(invoke.getUse(0));

		if (def instanceof AstLexicalRead lexical) {
			// A builtin is read from the script's scope; a name defined by an enclosing function (a closure over a parameter named
			// `map`, say) is that function's binding, not the builtin.
			Access[] accesses = lexical.getAccesses();
			return accesses.length > 0 && isUnboundBuiltin(accesses[0].getName().fst, accesses[0].getName().snd, invoke, callGraph);
		}

		if (def instanceof AstGlobalRead global) {
			String name = global.getGlobalName();
			return name.startsWith(GLOBAL_PREFIX)
					&& isUnboundBuiltin(name.substring(GLOBAL_PREFIX.length()), scriptOf(node), invoke, callGraph);
		}

		if (def instanceof PythonPropertyRead read) {
			// A method given a function to call (`list.sort(key=...)`) may compute tensors through it.
			if (invoke.getKeywords().contains(KEY_KEYWORD))
				return false;

			PointerKey receiver = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef());
			boolean any = false;

			for (InstanceKey instanceKey : pointerAnalysis.getPointsToSet(receiver)) {
				if (!PYTHON_BUILTIN_VALUE_TYPE_NAMES.contains(instanceKey.concreteType().getName().toString()))
					return false;

				any = true;
			}

			// An empty receiver set is unknown, not builtin.
			return any;
		}

		return false;
	}

	/**
	 * True iff {@code invoke} gives {@code key=} to a keyed builtin ({@code min}, {@code max} or {@code sorted}) or to a method on a
	 * builtin value ({@code list.sort}). The key function may compute tensors, and Ariadne may resolve the call to the builtin's summary
	 * without following the key function, so such a call counts whatever its targets.
	 */
	private static boolean passesKeyFunctionToBuiltin(CGNode node, PythonInvokeInstruction invoke, DefUse defUse,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		if (!invoke.getKeywords().contains(KEY_KEYWORD))
			return false;

		SSAInstruction def = defUse.getDef(invoke.getUse(0));
		String name = def instanceof AstLexicalRead lexical && lexical.getAccesses().length > 0 ? lexical.getAccesses()[0].getName().fst
				: def instanceof AstGlobalRead global && global.getGlobalName().startsWith(GLOBAL_PREFIX)
						? global.getGlobalName().substring(GLOBAL_PREFIX.length())
						: null;

		if (name != null)
			return KEYED_BUILTIN_NAMES.contains(name);

		if (def instanceof PythonPropertyRead read) {
			PointerKey receiver = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef());

			for (InstanceKey instanceKey : pointerAnalysis.getPointsToSet(receiver))
				if (PYTHON_BUILTIN_VALUE_TYPE_NAMES.contains(instanceKey.concreteType().getName().toString()))
					return true;
		}

		return false;
	}

	/**
	 * True iff {@code invoke} calls a name the script rebinds from a Python builtin, such as {@code sum} after
	 * {@code sum = getattr(tf, "reduce_sum")}, and the call graph resolves it to the builtin's own summary. When the rebinding's value has
	 * no abstract object, Ariadne resolves the call to the builtin, so such a resolved call does not show that the callee is the builtin.
	 */
	private static boolean callsRebindingOfBuiltin(CGNode node, PythonInvokeInstruction invoke, DefUse defUse, CallGraph callGraph) {
		Set<CGNode> targets = callGraph.getPossibleTargets(node, invoke.getCallSite());
		SSAInstruction def = defUse.getDef(invoke.getUse(0));
		String name = null;
		String script = null;

		if (def instanceof AstLexicalRead lexical && lexical.getAccesses().length > 0) {
			name = lexical.getAccesses()[0].getName().fst;
			script = lexical.getAccesses()[0].getName().snd;
		} else if (def instanceof AstGlobalRead global && global.getGlobalName().startsWith(GLOBAL_PREFIX)) {
			name = global.getGlobalName().substring(GLOBAL_PREFIX.length());
			script = scriptOf(node);
		}

		if (name == null || script == null || !script.equals(scriptOf(script)) || !PYTHON_BUILTIN_NAMES.contains(name)
				|| !boundNames(callGraph, script).contains(name))
			return false;

		// Only a call resolved to the builtin's own summary is suspect; one resolved to the rebinding (a user's `def max`) is scanned like
		// any other call, and one with no target is already counted by the target-less check.
		String summary = BUILTIN_PRELUDE_TYPE_NAME_PREFIX + name;
		return !targets.isEmpty() && targets.stream().allMatch(t -> t.getMethod().getDeclaringClass().getName().toString().equals(summary));
	}

	/**
	 * True iff {@code invoke} calls only the Python builtin {@code name}: the call has one target, which isn't program code
	 * ({@link CallTargets#isProgramCode}), the engine names {@code builtins.name} as the only API the call invokes
	 * ({@link TensorFlowApis}), and the call is not of a name the script rebinds, which Ariadne may resolve to the builtin too
	 * ({@link #callsRebindingOfBuiltin}).
	 *
	 * @param builder The call-graph builder, which the engine asks for the APIs the call invokes.
	 * @param node The node whose IR holds {@code invoke}.
	 * @param invoke The call.
	 * @param name The builtin's name, such as {@code len}.
	 * @return True iff the builtin {@code name} is the only callee of {@code invoke}.
	 */
	static boolean callsBuiltin(PropagationCallGraphBuilder builder, CGNode node, PythonInvokeInstruction invoke, String name) {
		CallGraph callGraph = builder.getCallGraph();
		Set<CGNode> targets = callGraph.getPossibleTargets(node, invoke.getCallSite());
		// One target: the engine's names don't say that a call reaches nothing else, since a target it can't name adds no name.
		return targets.size() == 1 && targets.stream().noneMatch(CallTargets::isProgramCode)
				&& TensorFlowApis.of(builder, node, invoke).equals(Set.of(BUILTINS_MODULE_NAME + "." + name))
				&& !callsRebindingOfBuiltin(node, invoke, node.getDU(), callGraph);
	}

	/**
	 * True iff {@code name}, read in the scope {@code definer}, is a Python builtin that {@code invoke} calls without a function argument:
	 * the scope is a script's, the script binds no such name at module scope, and a keyed builtin is not given {@code key=}.
	 */
	private static boolean isUnboundBuiltin(String name, String definer, PythonInvokeInstruction invoke, CallGraph callGraph) {
		if (!PYTHON_BUILTIN_CALLABLES.contains(name) || definer == null || !definer.equals(scriptOf(definer)))
			return false;

		if (KEYED_BUILTIN_NAMES.contains(name) && invoke.getKeywords().contains(KEY_KEYWORD))
			return false;

		return !boundNames(callGraph, definer).contains(name);
	}

	/**
	 * True iff {@code def}, the definition of a value a script writes into its scope under {@code name}, is the builtin {@code name}
	 * itself: Ariadne's import of it ({@code import()} on the class {@code L<name>}) or its prelude object (a
	 * {@code Lwala/builtin/<name>}).
	 */
	private static boolean exposesBuiltin(SSAInstruction def, String name) {
		if (def instanceof SSAAbstractInvokeInstruction invoke && invoke.isStatic())
			return invoke.getDeclaredTarget().getDeclaringClass().getName().toString().equals("L" + name)
					&& invoke.getDeclaredTarget().getName().toString().equals(BUILTIN_IMPORT_METHOD_NAME);

		return def instanceof SSANewInstruction allocation
				&& allocation.getConcreteType().getName().toString().equals(BUILTIN_PRELUDE_TYPE_NAME_PREFIX + name);
	}

	/**
	 * The script that a declaring-class or scope name belongs to: the name up to and including its {@code .py}, so that
	 * {@code Lscript pkg/m.py/C/f} gives {@code Lscript pkg/m.py}.
	 */
	static String scriptOf(String name) {
		int end = name.indexOf(".py/");
		return end < 0 ? name : name.substring(0, end + ".py".length());
	}

	private static String scriptOf(CGNode node) {
		return scriptOf(node.getMethod().getDeclaringClass().getName().toString());
	}

	/**
	 * The names {@code script} binds at module scope: its global writes from any of its call-graph nodes, and its body's lexical writes
	 * other than the builtins it exposes to nested functions.
	 */
	private static Set<String> boundNames(CallGraph callGraph, String script) {
		return SCRIPT_BOUND_NAMES.computeIfAbsent(callGraph, k -> new ConcurrentHashMap<>()).computeIfAbsent(script, k -> {
			Set<String> names = new HashSet<>();

			for (CGNode node : callGraph) {
				String declaringClass = node.getMethod().getDeclaringClass().getName().toString();

				// A global write binds the name at module scope from anywhere in the script (`global len; len = ...` in a function);
				// a lexical write does so only from the script's own body.
				if (!scriptOf(declaringClass).equals(script) || node.getIR() == null)
					continue;

				boolean scriptBody = declaringClass.equals(script);

				for (SSAInstruction instruction : Iterator2Iterable.make(node.getIR().iterateNormalInstructions()))
					if (instruction instanceof AstGlobalWrite write && write.getGlobalName().startsWith(GLOBAL_PREFIX))
						names.add(write.getGlobalName().substring(GLOBAL_PREFIX.length()));
					else if (scriptBody && instruction instanceof AstLexicalWrite write)
						// The script also writes into its scope the builtins its nested functions read, from the builtin's own import
						// or prelude object. A write of anything else, such as `sum = getattr(tf, "reduce_sum")`, is a binding.
						for (int i = 0; i < write.getAccessCount(); i++) {
							String name = write.getAccess(i).getName().fst;

							if (!exposesBuiltin(node.getDU().getDef(write.getUse(i)), name))
								names.add(name);
						}
			}

			return names;
		});
	}

	/** True iff {@code node}'s declaring class is in the TensorFlow namespace, i.e. a modeled op or library node rather than user code. */
	static boolean isTensorFlowNode(CGNode node) {
		String name = node.getMethod().getDeclaringClass().getReference().getName().toString();
		return name.startsWith(TENSORFLOW_MODULE_TYPE_NAME);
	}

	/**
	 * True iff {@code test} holds of a normal instruction of {@code node} or of a node it transitively calls. This is the walk of the
	 * transitive call-graph preconditions, such as {@link PreconditionFailure#HAS_EAGER_ONLY_CALLS} and
	 * {@link PreconditionFailure#RESHAPES_WITH_SCALAR_SHAPE}. Only program bodies are tested: the walk passes through TensorFlow library
	 * nodes ({@link #isTensorFlowNode(CGNode)}) without testing their instructions, to reach the program callbacks they call.
	 *
	 * @param callGraph The call graph, whose successors the walk follows.
	 * @param node The call-graph node to start from.
	 * @param test The test, given each instruction with the node whose IR contains it.
	 * @return True iff {@code test} holds of an instruction of a program body reachable from {@code node}.
	 */
	static boolean reachesInstruction(CallGraph callGraph, CGNode node, BiPredicate<CGNode, SSAInstruction> test) {
		return reachesInstruction(callGraph, node, test, false);
	}

	/**
	 * True iff {@code test} holds of a normal instruction of {@code node} or of a node it transitively calls, as
	 * {@link #reachesInstruction(CallGraph, CGNode, BiPredicate)} decides, except that the instructions of TensorFlow library nodes
	 * ({@link #isTensorFlowNode(CGNode)}) are tested too when {@code testLibraryNodes} holds. A fact the engine models inside a library
	 * summary, such as the variable creation of a built-in Keras layer's first call, is found only so.
	 *
	 * @param callGraph The call graph, whose successors the walk follows.
	 * @param node The call-graph node to start from.
	 * @param test The test, given each instruction with the node whose IR contains it.
	 * @param testLibraryNodes Whether the instructions of the TensorFlow library nodes the walk passes through are tested as well.
	 * @return True iff {@code test} holds of an instruction of a tested body reachable from {@code node}.
	 */
	static boolean reachesInstruction(CallGraph callGraph, CGNode node, BiPredicate<CGNode, SSAInstruction> test,
			boolean testLibraryNodes) {
		return reachesInstruction(callGraph, node, test, testLibraryNodes, Sets.newHashSet());
	}

	private static boolean reachesInstruction(CallGraph callGraph, CGNode node, BiPredicate<CGNode, SSAInstruction> test,
			boolean testLibraryNodes, Set<CGNode> seen) {
		if (!seen.add(node))
			return false;

		if (testLibraryNodes || !isTensorFlowNode(node)) {
			IR ir = node.getIR();

			if (ir != null)
				for (SSAInstruction instruction : Iterator2Iterable.make(ir.iterateNormalInstructions()))
					if (test.test(node, instruction))
						return true;
		}

		for (Iterator<CGNode> succNodes = callGraph.getSuccNodes(node); succNodes.hasNext();)
			if (reachesInstruction(callGraph, succNodes.next(), test, testLibraryNodes, seen))
				return true;

		return false;
	}

	/** The origin set of a value produced by numpy only: tensor-convertible, but not a TensorFlow computation. */
	private static final Set<TensorOrigin> NUMPY_ONLY = Set.of(TensorOrigin.NUMPY);

	/**
	 * Origin markers that record where a type came from rather than what produced the value, so they say nothing about whether a def is a
	 * TensorFlow computation. {@link TensorOrigin#ANNOTATION} marks a type supplied by a user annotation (wala/ML#370); a numpy value does
	 * not become a TensorFlow computation because someone wrote its type down.
	 * <p>
	 * These are removed before the numpy-only comparison below. Comparing the raw set against {@code {NUMPY}} was a claim that the origin
	 * vocabulary is closed over producers, which stopped holding when {@code ANNOTATION} joined it: an annotated numpy value carries
	 * {@code {NUMPY, ANNOTATION}}, which is not equal to {@code {NUMPY}}, so the def counted as a computation on the strength of its type
	 * having been annotated. An exact-match test against a set is a closed-vocabulary claim and grows wrong silently.
	 */
	private static final Set<TensorOrigin> NON_PRODUCER_ORIGINS = Set.of(TensorOrigin.ANNOTATION);

	/**
	 * True iff {@code instruction} defines a tensor-typed value whose origin is not numpy-only. A def is a TensorFlow computation when it
	 * is tensor-typed (its pointer key is in {@code tensorTypedKeys}) and its origins are anything other than exactly {@code {NUMPY}}: a
	 * TensorFlow origin, a parameter origin (a tensor parameter is a symbolic tensor under tracing regardless of its eager feeds,
	 * wala/ML#726), a mixed set such as {@code {NUMPY, TENSORFLOW}} (a mixed op dispatches to TensorFlow), or origin-free (no evidence
	 * keeps the pre-provenance reading). A numpy-only def (a numpy operator, ndarray method, or numpy-returning call) is tensor-convertible
	 * but not a computation. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/774, wala/ML#724, and wala/ML#726.
	 */
	private static boolean definesTensor(CGNode node, SSAInstruction instruction, PointerAnalysis<InstanceKey> pointerAnalysis,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		for (int i = 0; i < instruction.getNumberOfDefs(); i++) {
			PointerKey pointerKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, instruction.getDef(i));
			Set<TensorOrigin> origins = tensorTypedKeys.get(pointerKey);

			if (origins != null && !producerOrigins(origins).equals(NUMPY_ONLY))
				return true;
		}

		return false;
	}

	/**
	 * The given origins less the markers that record type provenance rather than production, so the numpy-only test compares producers
	 * against producers. Returns the argument itself when nothing is removed, which is the overwhelmingly common case.
	 * <p>
	 * Public (rather than {@code private}) so the vocabulary rule can be exercised with a hand-built origin set, the same seam
	 * {@link Function#inferSpec(Set)} uses. {@link #performsTensorFlowOp} cannot stand in: reaching it needs a call graph, and the
	 * {@code {NUMPY, ANNOTATION}} case additionally needs a type-annotation sidecar seeding a numpy value, which no fixture can currently
	 * supply.
	 *
	 * @param origins A value's recorded origins.
	 * @return The producer-bearing subset.
	 */
	public static Set<TensorOrigin> producerOrigins(Set<TensorOrigin> origins) {
		if (Collections.disjoint(origins, NON_PRODUCER_ORIGINS))
			return origins;

		Set<TensorOrigin> producers = EnumSet.copyOf(origins);
		producers.removeAll(NON_PRODUCER_ORIGINS);
		return producers;
	}

	private static boolean invokesTensorFlowOp(CGNode node, PythonInvokeInstruction invoke, DefUse defUse,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		int callee = invoke.getUse(0); // the invoked function (a reference to the callee).

		// Modeled op: the callee points to a TensorFlow function instance.
		if (pointsToType(node, callee, pointerAnalysis, TENSORFLOW_FUNCTION_TYPE_NAME_PREFIX, false))
			return true;

		// Unmodeled op: resolve the callee's fully-qualified name from the IR and test it against the TensorFlow namespace.
		String fqn = resolveCalleeFullyQualifiedName(node, callee, defUse, pointerAnalysis);

		return fqn != null && fqn.startsWith(TENSORFLOW_FQN_PREFIX) && NON_OP_TENSORFLOW_FQN_PREFIXES.stream().noneMatch(fqn::startsWith);
	}

	/**
	 * Resolves the fully-qualified name of the callee referenced by {@code use} (e.g. {@code tensorflow.train.Feature}) by walking the
	 * attribute (property-read) chain in {@code node}'s IR back to the TensorFlow module, or {@code null} when the chain does not root at
	 * the TensorFlow module.
	 */
	static String resolveCalleeFullyQualifiedName(CGNode node, int use, DefUse defUse, PointerAnalysis<InstanceKey> pointerAnalysis) {
		SSAInstruction def = defUse.getDef(use);

		if (def instanceof PythonPropertyRead read) {
			String member = resolveStringConstant(node, read.getMemberRef(), pointerAnalysis);

			if (member == null)
				return null;

			int objectRef = read.getObjectRef();

			// If the receiver is the TensorFlow module, we have reached the root of the chain.
			if (isTensorFlowModule(node, objectRef, defUse, pointerAnalysis))
				return TENSORFLOW_FQN_PREFIX + member;

			// Otherwise, continue up the attribute chain, e.g. tf.train.Feature.
			String base = resolveCalleeFullyQualifiedName(node, objectRef, defUse, pointerAnalysis);

			return base == null ? null : base + "." + member;
		}

		return null;
	}

	/**
	 * True iff {@code use} refers to the TensorFlow module. Prefers points-to (precise), but falls back to the module import alias on a
	 * global read: a module-level {@code import tensorflow as tf} frequently leaves the {@code tf} global with an empty points-to set in a
	 * given call-graph context, which would otherwise strand every {@code tf.<op>} call as unresolvable and misreport the enclosing
	 * function as performing no tensor computation. The fallback keys off the global's name, so a non-TensorFlow global that happens to be
	 * named {@code tf} would match; that is incompleteness-safe here, since over-recognizing a tensor op only lets an eager function
	 * hybridize (the pre-benefit-signal default). See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/709.
	 */
	private static boolean isTensorFlowModule(CGNode node, int use, DefUse defUse, PointerAnalysis<InstanceKey> pointerAnalysis) {
		if (pointsToType(node, use, pointerAnalysis, TENSORFLOW_MODULE_TYPE_NAME, true))
			return true;

		return defUse.getDef(use) instanceof AstGlobalRead global && TENSORFLOW_MODULE_GLOBAL_NAMES.contains(global.getGlobalName());
	}

	/**
	 * Global-read names identifying the numpy/scipy modules by import alias, mirroring {@link #TENSORFLOW_MODULE_GLOBAL_NAMES}. Unlike the
	 * TensorFlow fallback, whose over-recognition is incompleteness-safe (it only lets an eager function hybridize), over-recognition here
	 * over-blocks: a non-numpy global named {@code np} would fail a consuming precondition. Accepted safety-first; the evaluation measures
	 * the cost. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/740.
	 */
	static final Set<String> NUMPY_MODULE_GLOBAL_NAMES = Set.of("global numpy", "global np", "global scipy", "global sp");

	/** Type-name prefixes of the numpy/scipy module objects, for the points-to (precise) branch of the module test. */
	static final Set<String> NUMPY_MODULE_TYPE_NAME_PREFIXES = Set.of("Lnumpy", "Lscipy");

	/**
	 * True iff {@code use} refers to the numpy/scipy module. Prefers points-to; falls back to the import alias on a global read. Shared by
	 * the numpy-application precondition and the statically-read-axis walk's NumPy integer sinks (issue 882).
	 *
	 * @param node The call-graph node whose IR contains {@code use}.
	 * @param use The value number to test.
	 * @param defUse The def-use chains of {@code node}'s IR.
	 * @param pointerAnalysis The pointer analysis.
	 * @return True iff {@code use} refers to the numpy/scipy module.
	 */
	static boolean isNumpyModule(CGNode node, int use, DefUse defUse, PointerAnalysis<InstanceKey> pointerAnalysis) {
		for (String prefix : NUMPY_MODULE_TYPE_NAME_PREFIXES)
			if (pointsToType(node, use, pointerAnalysis, prefix, false))
				return true;

		return defUse.getDef(use) instanceof AstGlobalRead global && NUMPY_MODULE_GLOBAL_NAMES.contains(global.getGlobalName());
	}

	/** The string value of a {@link ConstantKey} in {@code use}'s points-to set, or {@code null} if none. */
	static String resolveStringConstant(CGNode node, int use, PointerAnalysis<InstanceKey> pointerAnalysis) {
		PointerKey pointerKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, use);

		for (InstanceKey instanceKey : pointerAnalysis.getPointsToSet(pointerKey))
			if (instanceKey instanceof ConstantKey<?> constantKey && constantKey.getValue() instanceof String value)
				return value;

		return null;
	}

	/**
	 * True iff any instance in {@code use}'s points-to set has a concrete type whose name equals (when {@code exact}) or starts with (when
	 * not {@code exact}) {@code typeName}.
	 */
	static boolean pointsToType(CGNode node, int use, PointerAnalysis<InstanceKey> pointerAnalysis, String typeName, boolean exact) {
		PointerKey pointerKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, use);

		for (InstanceKey instanceKey : pointerAnalysis.getPointsToSet(pointerKey)) {
			String name = instanceKey.concreteType().getReference().getName().toString();

			if (exact ? name.equals(typeName) : name.startsWith(typeName))
				return true;
		}

		return false;
	}

	/**
	 * Returns true iff the given type is a built-in Python container in the engine's element model: a list, tuple, set, dict or
	 * {@code enumerate} object, as {@link PythonTypes#isContainer(TypeReference)} decides.
	 *
	 * @param reference The type in question.
	 * @return True iff the engine counts the type as a container.
	 */
	public static boolean isContainerType(TypeReference reference) {
		return PythonTypes.isContainer(reference);
	}

	/**
	 * Returns true iff the given type is a positionally-indexed Python sequence: a list or tuple, as
	 * {@link PythonTypes#isSequence(TypeReference)} decides. The subset of {@link #isContainerType(TypeReference)} whose elements the
	 * nested-spec reduction can model positionally; dicts, sets, and {@code enumerate} objects are containers but not sequences (#781).
	 *
	 * @param reference The type in question.
	 * @return True iff the type is {@code list} or {@code tuple}.
	 */
	public static boolean isSequenceType(TypeReference reference) {
		return PythonTypes.isSequence(reference);
	}

	@SuppressWarnings({ "rawtypes", "unchecked" })
	public static void addEntryPoints(Collection target, Iterable source) {
		for (Object entryPoint : source)
			if (target.add(entryPoint))
				LOG.info("Adding entrypoint: " + entryPoint);
	}

	public static Set<NewSiteReference> getAllNewSiteReferences(int use, DefUse du) {
		return getAllNewSiteReferences(use, du, new HashSet<>());
	}

	private static Set<NewSiteReference> getAllNewSiteReferences(int use, DefUse du, Set<PythonPropertyWrite> seen) {
		Set<NewSiteReference> ret = new HashSet<>();
		SSAInstruction def = du.getDef(use);

		if (def != null && def instanceof SSANewInstruction) {
			SSANewInstruction newInstruction = (SSANewInstruction) def;
			NewSiteReference newSite = newInstruction.getNewSite();
			ret.add(newSite);

			for (Iterator<SSAInstruction> uses = du.getUses(def.getDef()); uses.hasNext();) {
				SSAInstruction useInstruction = uses.next();

				if (useInstruction instanceof PythonPropertyWrite) {
					PythonPropertyWrite write = (PythonPropertyWrite) useInstruction;

					if (!seen.contains(write)) {
						seen.add(write);
						int value = write.getValue();
						ret.addAll(getAllNewSiteReferences(value, du, seen));
					}
				}
			}
		}
		return ret;
	}

	public static Set<String> getAllParentNames(HierarchyNodeModel hierarchyNode, boolean onlyLastSegment) {
		Set<String> ret = new HashSet<>();

		if (hierarchyNode != null) {
			if (hierarchyNode.ast != null)
				ret.addAll(NodeUtils.getParentNames(hierarchyNode.ast, onlyLastSegment));

			for (HierarchyNodeModel parenNode : hierarchyNode.parents)
				ret.addAll(getAllParentNames(parenNode, onlyLastSegment));
		}

		return ret;
	}
}
