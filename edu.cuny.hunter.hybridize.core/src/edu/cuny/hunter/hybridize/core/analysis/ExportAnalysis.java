package edu.cuny.hunter.hybridize.core.analysis;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.ir.ssa.AstLexicalAccess.Access;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.ssa.PythonPropertyWrite;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.Iterator2Iterable;

/**
 * Finds the values a program exports through a TensorFlow interface that outlives it: a SavedModel written by {@code tf.saved_model.save}
 * or {@code tf.keras.models.save_model}, or a TensorFlow Lite model converted by {@code tf.lite.TFLiteConverter}, and those a {@code save}
 * call on another object possibly exports. A function exported this way has its input signature fixed by the exported interface as well as
 * by its callers, so narrowing a supplied signature there is declined even under the closed-world assumption (issue 808).
 * <p>
 * Only true exports count. A {@code get_concrete_function} call that only forces a trace fixes no external interface, so it is not an
 * export unless its result reaches a SavedModel's {@code signatures} or a TensorFlow Lite conversion.
 * <p>
 * The analysis does not rely on call-graph edges into the export APIs, which the TensorFlow summaries do not model. It recognizes each call
 * in a reachable node by its attribute names ({@code saved_model.save}, {@code save}, {@code models.save_model},
 * {@code TFLiteConverter.from_concrete_functions}, {@code TFLiteConverter.from_keras_model}) and reads what each argument points to. The
 * module is matched by the name it is read through, so an alias that renames it, or a function imported from it by name, is not recognized.
 * When an export call's exported argument points to nothing the analysis can see, as for an instance of a class the summaries do not model,
 * what it exports is unknown, and every function not otherwise found exported is reported as possibly exported. A {@code save} call on
 * another receiver may be a Keras model saving itself, but such calls are common on other objects too, so the functions it reaches are
 * reported as possibly exported rather than exported; a receiver that points to nothing is ignored.
 * <p>
 * An object exported whole exports the functions reachable through its fields, which covers its methods, its attributes, and objects it
 * holds as attributes, such as submodules. A layer that a functional Keras model reaches only through its graph of inputs and outputs is
 * not among its fields, so its functions are not found.
 * <p>
 * The functions a save call's {@code signatures} exports, as its value, as an entry of a container it is, or through a concrete function
 * one of them gives, are also kept apart ({@link #isSignature}): TensorFlow builds a serving signature only from a {@code tf.function}, so
 * such a function must stay hybrid (issue 1352).
 */
public class ExportAnalysis {

	/** The attribute naming the SavedModel module. */
	private static final String SAVED_MODEL = "saved_model";

	/** The SavedModel export function. */
	private static final String SAVE = "save";

	/** The Keras model-saving function, reached as {@code tf.keras.models.save_model}. */
	private static final String SAVE_MODEL = "save_model";

	/** The attribute naming the Keras models module. */
	private static final String MODELS = "models";

	/** The prefix the front end gives a global variable's name. */
	private static final String GLOBAL_PREFIX = "global ";

	/** The attribute naming the TensorFlow Lite converter class. */
	private static final String TFLITE_CONVERTER = "TFLiteConverter";

	/** The converter factory taking concrete functions. */
	private static final String FROM_CONCRETE_FUNCTIONS = "from_concrete_functions";

	/** The converter factory taking a Keras model. */
	private static final String FROM_KERAS_MODEL = "from_keras_model";

	/** The field in which the TensorFlow summaries' {@code tf.function} wrapper holds the function it wraps. */
	private static final String FUNC_FIELD = "func";

	/** The method turning a {@code tf.function} into a concrete function. */
	private static final String GET_CONCRETE_FUNCTION = "get_concrete_function";

	/** The pointer analysis. */
	private final PointerAnalysis<InstanceKey> pointerAnalysis;

	/**
	 * The objects a SavedModel or a Keras-model conversion exports whole: every function stored on one of them is part of the exported
	 * interface. The front end stores an instance's methods, inherited ones included, on the instance, alongside any function assigned to
	 * one of its attributes.
	 */
	private final Set<InstanceKey> exportedObjects = new HashSet<>();

	/**
	 * The objects a {@code save} call on a receiver other than the SavedModel module is made on. The receiver may be a Keras model saving
	 * itself, or any other object with a {@code save} method, so the functions stored on it are possibly exported.
	 */
	private final Set<InstanceKey> possiblyExportedObjects = new HashSet<>();

	/** The values exported as functions: a SavedModel's {@code signatures}, and the functions a concrete-function conversion was given. */
	private final Set<InstanceKey> exportedFunctions = new HashSet<>();

	/**
	 * The values a save call's {@code signatures} exports as functions: the argument itself, and the receiver of the
	 * {@code get_concrete_function} call defining it or an entry of a container literal written at the call. A subset of
	 * {@link #exportedFunctions} once the scan ends.
	 */
	private final Set<InstanceKey> signatureFunctions = new HashSet<>();

	/** The exported {@code signatures} containers, whose elements are exported functions too. */
	private final Set<InstanceKey> exportedContainers = new HashSet<>();

	/**
	 * The exported containers written as a literal at the export call, whose entries {@link #addSignatures} resolved one by one there,
	 * unwrapping any {@code get_concrete_function} entry the container's own fields cannot show.
	 */
	private final Set<InstanceKey> literalContainers = new HashSet<>();

	/**
	 * The types of the exported functions' own objects, resolved once after the scan: each exported function, each function a
	 * {@code tf.function} wrapper among them wraps, each element of an exported container, and each function stored on an object exported
	 * whole.
	 */
	private final Set<String> exportedFunctionTypes = new HashSet<>();

	/** The types of the functions stored on a possibly exported object ({@link #possiblyExportedObjects}). */
	private final Set<String> possiblyExportedFunctionTypes = new HashSet<>();

	/**
	 * The types of the functions a save call's {@code signatures} exports, resolved once after the scan as {@link #exportedFunctionTypes}
	 * is, from {@link #signatureFunctions} and the elements of the exported containers.
	 */
	private final Set<String> signatureFunctionTypes = new HashSet<>();

	/** Whether some explicit export call's exported argument points to nothing the analysis can see, so what it exports is unknown. */
	private boolean unresolved;

	/**
	 * Scans every node of the call graph for export calls.
	 *
	 * @param callGraph The call graph.
	 * @param pointerAnalysis The pointer analysis.
	 */
	public ExportAnalysis(CallGraph callGraph, PointerAnalysis<InstanceKey> pointerAnalysis) {
		this.pointerAnalysis = pointerAnalysis;

		for (CGNode node : callGraph) {
			IR ir = node.getIR();

			if (ir == null)
				continue;

			DefUse defUse = node.getDU();

			for (SSAInstruction instruction : Iterator2Iterable.make(ir.iterateNormalInstructions()))
				if (instruction instanceof PythonInvokeInstruction invoke)
					this.scan(node, invoke, defUse);
		}

		this.resolveTypes();
	}

	/**
	 * Resolves the exported instances to the types {@link #isExported} compares against. An index of the instance fields, built once,
	 * reaches the function a {@code tf.function} wrapper holds in its {@code func} field (the TensorFlow summaries model
	 * {@code tf.function(fn, ...)} that way), the elements of an exported {@code signatures} container, and the functions stored on an
	 * object exported whole or on any object it reaches through its fields. The same walk from the objects a generic {@code save} call is
	 * made on finds the possibly exported functions.
	 */
	private void resolveTypes() {
		this.exportedFunctions.addAll(this.signatureFunctions);

		for (InstanceKey instance : this.exportedFunctions)
			this.exportedFunctionTypes.add(getTypeName(instance.concreteType().getReference()));

		for (InstanceKey instance : this.signatureFunctions)
			this.signatureFunctionTypes.add(getTypeName(instance.concreteType().getReference()));

		if (this.exportedFunctions.isEmpty() && this.exportedContainers.isEmpty() && this.exportedObjects.isEmpty()
				&& this.possiblyExportedObjects.isEmpty())
			return;

		Map<InstanceKey, List<InstanceFieldPointerKey>> fields = new HashMap<>();

		for (PointerKey key : this.pointerAnalysis.getPointerKeys())
			if (key instanceof InstanceFieldPointerKey field)
				fields.computeIfAbsent(field.getInstanceKey(), k -> new ArrayList<>()).add(field);

		for (InstanceKey function : this.exportedFunctions)
			for (InstanceFieldPointerKey field : fields.getOrDefault(function, List.of()))
				if (field instanceof InstanceFieldKey named && FUNC_FIELD.equals(named.getField().getName().toString())) {
					this.addValueTypes(field, this.exportedFunctionTypes);

					if (this.signatureFunctions.contains(function))
						this.addValueTypes(field, this.signatureFunctionTypes);
				}

		for (InstanceKey container : this.exportedContainers) {
			List<InstanceFieldPointerKey> entries = fields.getOrDefault(container, List.of());
			boolean literal = this.literalContainers.contains(container);

			// A container built elsewhere is seen only through its fields, so an entry that points to nothing, such as a concrete function,
			// or no entries at all, leave what it exports unknown. A literal's entries were resolved at the call.
			if (!literal && entries.isEmpty())
				this.unresolved = true;

			// Every exported container is a `signatures` argument or one of its values, so its entries are signatures too.
			for (InstanceFieldPointerKey field : entries) {
				this.addValueTypes(field, this.signatureFunctionTypes);

				if (!this.addValueTypes(field, this.exportedFunctionTypes) && !literal)
					this.unresolved = true;
			}
		}

		// A function stored on an object saved whole is exported with it: a method of its class, inherited ones included, which the front
		// end stores on the instance, and a function assigned to an attribute (for example, `module.serve = serve`). So is one stored on an
		// object it holds as an attribute, such as a submodule, however deeply nested.
		this.addReachableTypes(fields, this.exportedObjects, this.exportedFunctionTypes);
		this.addReachableTypes(fields, this.possiblyExportedObjects, this.possiblyExportedFunctionTypes);
	}

	/**
	 * Records the types of everything reachable through the fields of the given objects.
	 *
	 * @param fields The instance fields of each object.
	 * @param roots The objects to start from.
	 * @param into The set of types to add to.
	 */
	private void addReachableTypes(Map<InstanceKey, List<InstanceFieldPointerKey>> fields, Set<InstanceKey> roots, Set<String> into) {
		Deque<InstanceKey> worklist = new ArrayDeque<>(roots);
		Set<InstanceKey> visited = new HashSet<>(roots);

		while (!worklist.isEmpty())
			for (InstanceFieldPointerKey field : fields.getOrDefault(worklist.pop(), List.of()))
				for (InstanceKey value : this.pointerAnalysis.getPointsToSet(field)) {
					into.add(getTypeName(value.concreteType().getReference()));

					if (visited.add(value))
						worklist.push(value);
				}
	}

	/**
	 * Records the types of what a field points to.
	 *
	 * @param field The field.
	 * @param into The set of types to add to.
	 * @return True iff the field points to anything.
	 */
	private boolean addValueTypes(PointerKey field, Set<String> into) {
		boolean any = false;

		for (InstanceKey value : this.pointerAnalysis.getPointsToSet(field)) {
			into.add(getTypeName(value.concreteType().getReference()));
			any = true;
		}

		return any;
	}

	/**
	 * Records what an export call exports, if {@code invoke} is one.
	 *
	 * @param node The node containing the call.
	 * @param invoke The call.
	 * @param defUse The node's def-use information.
	 */
	private void scan(CGNode node, PythonInvokeInstruction invoke, DefUse defUse) {
		String member = this.getMemberName(node, defUse, invoke.getUse(0));
		String receiver = this.getReceiverName(node, defUse, invoke.getUse(0));

		if (SAVE.equals(member) && SAVED_MODEL.equals(receiver)) {
			// tf.saved_model.save(obj, export_dir, signatures=None, options=None)
			this.addPointsToOrFlag(node, getArgument(invoke, 1, "obj"), this.exportedObjects);
			this.addSignatures(node, defUse, getArgument(invoke, 3, "signatures"));
		} else if (SAVE.equals(member)) {
			// model.save(filepath, overwrite=True, include_optimizer=True, save_format=None, signatures=None, options=None, ...): a Keras
			// model saving itself, or any other object with a `save` method, so what it stores is only possibly exported.
			if (defUse.getDef(invoke.getUse(0)) instanceof PythonPropertyRead read)
				this.addPointsTo(node, read.getObjectRef(), this.possiblyExportedObjects);

			this.addSignatures(node, defUse, getArgument(invoke, 5, "signatures"));
		} else if (SAVE_MODEL.equals(member) && MODELS.equals(receiver)) {
			// tf.keras.models.save_model(model, filepath, overwrite=True, include_optimizer=True, save_format=None, signatures=None, ...)
			this.addPointsToOrFlag(node, getArgument(invoke, 1, "model"), this.exportedObjects);
			this.addSignatures(node, defUse, getArgument(invoke, 6, "signatures"));
		} else if (FROM_KERAS_MODEL.equals(member) && TFLITE_CONVERTER.equals(receiver))
			// tf.lite.TFLiteConverter.from_keras_model(model)
			this.addPointsToOrFlag(node, getArgument(invoke, 1, "model"), this.exportedObjects);
		else if (FROM_CONCRETE_FUNCTIONS.equals(member) && TFLITE_CONVERTER.equals(receiver)) {
			// tf.lite.TFLiteConverter.from_concrete_functions(funcs, trackable_obj=None): each element is the result of a
			// `get_concrete_function` call, whose receiver is the exported function.
			int funcs = getArgument(invoke, 1, "funcs");

			if (funcs != -1)
				for (int element : getElementValues(defUse, funcs))
					if (!this.addConcreteFunctionReceiver(node, defUse, element, this.exportedFunctions))
						this.unresolved = true;
		}
	}

	/**
	 * Records a {@code signatures} argument: what it points to, and the entries of a container it is (such as a dictionary). The summaries
	 * do not model {@code get_concrete_function}, so its result points to nothing; for the argument itself, or an entry of a container
	 * literal written here, defined by such a call, the function it is called on is recorded instead. Any other value, or entry, that
	 * points to nothing leaves what the call exports unknown.
	 *
	 * @param node The node.
	 * @param defUse The node's def-use information.
	 * @param signatures The argument value, or {@code -1} for none.
	 */
	private void addSignatures(CGNode node, DefUse defUse, int signatures) {
		if (signatures == -1)
			return;

		Set<InstanceKey> containers = new HashSet<>(this.exportedContainers);
		this.addPointsToAndElements(node, signatures, this.signatureFunctions);
		Set<Integer> elements = getElementValues(defUse, signatures);

		// A container literal allocated and written here has its entries resolved one by one below. One received from elsewhere, even if
		// written here too, may hold entries this node does not show, so it is left to the field check.
		if (defUse.getDef(signatures) instanceof SSANewInstruction && !elements.contains(signatures))
			for (InstanceKey container : this.exportedContainers)
				if (!containers.contains(container))
					this.literalContainers.add(container);

		for (int element : elements)
			if (!this.addConcreteFunctionReceiver(node, defUse, element, this.signatureFunctions) && !this.pointsToAnything(node, element))
				this.unresolved = true;
	}

	/**
	 * Whether {@code value} points to anything.
	 *
	 * @param node The node.
	 * @param value The value.
	 * @return True iff {@code value}'s points-to set is nonempty.
	 */
	private boolean pointsToAnything(CGNode node, int value) {
		PointerKey key = this.pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, value);
		return !this.pointerAnalysis.getPointsToSet(key).isEmpty();
	}

	/**
	 * Records the receiver of the {@code get_concrete_function} call defining {@code value}, if it is defined by one.
	 *
	 * @param node The node.
	 * @param defUse The node's def-use information.
	 * @param value The value.
	 * @param into The set to add to.
	 * @return True iff the receiver points to something.
	 */
	private boolean addConcreteFunctionReceiver(CGNode node, DefUse defUse, int value, Set<InstanceKey> into) {
		// TODO: Follow the concrete function's value instead once the engine gives a `get_concrete_function` result one
		// (https://github.com/wala/ML/issues/1433).
		return defUse.getDef(value) instanceof PythonInvokeInstruction call
				&& GET_CONCRETE_FUNCTION.equals(this.getMemberName(node, defUse, call.getUse(0)))
				&& defUse.getDef(call.getUse(0)) instanceof PythonPropertyRead read && this.addPointsTo(node, read.getObjectRef(), into);
	}

	/**
	 * The values written into the list or tuple literal {@code container}, or {@code container} itself when it is not written into in this
	 * node (for example, a single concrete function passed without a list). A store into a slice of the container, {@code funcs[:] = v},
	 * writes the elements of {@code v}, so those are taken instead of {@code v} (https://github.com/wala/ML/issues/1130).
	 *
	 * @param defUse The node's def-use information.
	 * @param container The container value.
	 * @return The element values.
	 */
	private static Set<Integer> getElementValues(DefUse defUse, int container) {
		return getElementValues(defUse, container, new HashSet<>());
	}

	/**
	 * The element values of {@code container}, as {@link #getElementValues(DefUse, int)} gives them, skipping the containers in
	 * {@code visited}, whose elements are already being taken, such as a container slice-stored into itself.
	 *
	 * @param defUse The node's def-use information.
	 * @param container The container value.
	 * @param visited The containers whose elements are being taken.
	 * @return The element values.
	 */
	private static Set<Integer> getElementValues(DefUse defUse, int container, Set<Integer> visited) {
		Set<Integer> ret = new HashSet<>();

		if (!visited.add(container))
			return ret;

		for (SSAInstruction use : Iterator2Iterable.make(defUse.getUses(container)))
			if (use instanceof PythonPropertyWrite write && write.getObjectRef() == container)
				if (defUse.getDef(write.getMemberRef()) instanceof SSANewInstruction key && key.getConcreteType().equals(PythonTypes.slice))
					ret.addAll(getElementValues(defUse, write.getValue(), visited));
				else
					ret.add(write.getValue());

		if (ret.isEmpty())
			ret.add(container);

		return ret;
	}

	/**
	 * The member name of the attribute read defining {@code value}, or {@code null} when it is not defined by one or the name is not a
	 * string constant.
	 *
	 * @param node The node.
	 * @param defUse The node's def-use information.
	 * @param value The value.
	 * @return The member name, or {@code null}.
	 */
	private String getMemberName(CGNode node, DefUse defUse, int value) {
		return defUse.getDef(value) instanceof PythonPropertyRead read
				? Util.resolveStringConstant(node, read.getMemberRef(), this.pointerAnalysis)
				: null;
	}

	/**
	 * The name of the receiver of the attribute read defining {@code value}: {@code saved_model} for {@code tf.saved_model.save}, whether
	 * the receiver is itself an attribute read or a variable, as after {@code from tensorflow import saved_model}.
	 *
	 * @param node The node.
	 * @param defUse The node's def-use information.
	 * @param value The value.
	 * @return The receiver's name, or {@code null}.
	 */
	private String getReceiverName(CGNode node, DefUse defUse, int value) {
		if (!(defUse.getDef(value) instanceof PythonPropertyRead read))
			return null;

		SSAInstruction receiver = defUse.getDef(read.getObjectRef());

		if (receiver instanceof PythonPropertyRead)
			return this.getMemberName(node, defUse, read.getObjectRef());

		if (receiver instanceof AstGlobalRead global) {
			String name = global.getGlobalName();
			return name.startsWith(GLOBAL_PREFIX) ? name.substring(GLOBAL_PREFIX.length()) : name;
		}

		if (receiver instanceof AstLexicalRead lexical) {
			Access[] accesses = lexical.getAccesses();
			return accesses.length > 0 ? accesses[0].getName().fst : null;
		}

		return null;
	}

	/**
	 * The value passed for a parameter, by position or by keyword, or {@code -1} when the call does not pass it.
	 *
	 * @param invoke The call.
	 * @param position The parameter's positional slot (the callee occupies slot 0).
	 * @param keyword The parameter's name.
	 * @return The argument value, or {@code -1}.
	 */
	private static int getArgument(PythonInvokeInstruction invoke, int position, String keyword) {
		if (invoke.getKeywords().contains(keyword))
			return invoke.getUse(keyword);

		if (invoke.getNumberOfPositionalParameters() > position)
			return invoke.getUse(position);

		return -1;
	}

	/**
	 * Adds what {@code value} points to.
	 *
	 * @param node The node.
	 * @param value The value.
	 * @param into The set to add to.
	 * @return True iff {@code value} points to something.
	 */
	private boolean addPointsTo(CGNode node, int value, Set<InstanceKey> into) {
		PointerKey key = this.pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, value);
		boolean any = false;

		for (InstanceKey instance : this.pointerAnalysis.getPointsToSet(key)) {
			into.add(instance);
			any = true;
		}

		return any;
	}

	/**
	 * Adds what an explicit export call's exported argument points to, recording that what the call exports is unknown when it points to
	 * nothing.
	 *
	 * @param node The node.
	 * @param value The value, or {@code -1} when the call does not pass it.
	 * @param into The set to add to.
	 */
	private void addPointsToOrFlag(CGNode node, int value, Set<InstanceKey> into) {
		if (value != -1 && !this.addPointsTo(node, value, into))
			this.unresolved = true;
	}

	/**
	 * Adds what {@code value} points to, recording any container among it (such as a {@code signatures} dictionary) so that its elements
	 * are resolved as exported functions too.
	 *
	 * @param node The node.
	 * @param value The value.
	 * @param into The set to add to.
	 */
	private void addPointsToAndElements(CGNode node, int value, Set<InstanceKey> into) {
		PointerKey key = this.pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, value);

		for (InstanceKey instance : this.pointerAnalysis.getPointsToSet(key))
			if (Util.isContainerType(instance.concreteType().getReference()))
				this.exportedContainers.add(instance);
			else
				into.add(instance);
	}

	/**
	 * Whether a function is part of an exported interface: its own object, or a {@code tf.function} wrapping it, is among the exported
	 * functions, or is stored on an object exported whole.
	 *
	 * @param functionType The type of the function's own object, i.e., its declaring-class reference.
	 * @return True iff the function is exported, false iff it is not, and {@code null} when it is not found exported but some export call's
	 *         exported value could not be resolved, or it is stored on an object a {@code save} call is made on.
	 */
	Boolean isExported(TypeReference functionType) {
		String name = getTypeName(functionType);

		if (this.exportedFunctionTypes.contains(name))
			return Boolean.TRUE;

		return this.unresolved || this.possiblyExportedFunctionTypes.contains(name) ? null : Boolean.FALSE;
	}

	/**
	 * Whether a function is exported as a serving signature: its own object, or a {@code tf.function} wrapping it, is passed as a save
	 * call's {@code signatures}, as an entry of a container passed there, or as the receiver of a {@code get_concrete_function} call whose
	 * result is either. TensorFlow builds a signature only from a {@code tf.function}, so removing such a function's decorator makes the
	 * save raise (issue 1352). Unlike {@link #isExported}, a function stored on an object saved whole is not a signature, and a
	 * {@code signatures} value that points to nothing the analysis can see makes no function one.
	 *
	 * @param functionType The type of the function's own object, i.e., its declaring-class reference.
	 * @return True iff the function is found exported as a signature.
	 */
	boolean isSignature(TypeReference functionType) {
		return this.signatureFunctionTypes.contains(getTypeName(functionType));
	}

	/**
	 * A type's name with the front end's method-object marker removed. A function's own object is typed by its declaring-class reference
	 * ({@code Lscript A.py/M/f}), while reading it as an attribute of an instance yields a method object whose type carries a {@code $}
	 * after the {@code L} ({@code L$script A.py/M/f}); both name the same function.
	 *
	 * @param type The type.
	 * @return The normalized name.
	 */
	private static String getTypeName(TypeReference type) {
		String name = type.getName().toString();
		return name.startsWith("L$") ? "L" + name.substring(2) : name;
	}
}
