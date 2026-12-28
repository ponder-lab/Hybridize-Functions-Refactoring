package edu.cuny.hunter.hybridize.core.analysis;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_LAYER_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.KERAS_MODEL_TYPE;
import static com.ibm.wala.cast.python.types.Util.getRelativeFilename;
import static com.ibm.wala.cast.python.util.Util.allocatedClass;
import static com.ibm.wala.cast.python.util.Util.findAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.isPythonScalarKey;
import static org.eclipse.core.runtime.Platform.getLog;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;

import org.eclipse.core.runtime.ILog;

import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.ir.ssa.AstLexicalAccess.Access;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.ir.ssa.AstLexicalWrite;
import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.EachElementGetInstruction;
import com.ibm.wala.cast.ir.ssa.EachElementHasNextInstruction;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ipa.callgraph.PytesttEntrypoint;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ipa.summaries.PythonConstructorFunction;
import com.ibm.wala.cast.python.loader.IPythonClass;
import com.ibm.wala.cast.python.loader.StarFormalDeclaration;
import com.ibm.wala.cast.python.ml.client.CallTargets;
import com.ibm.wala.cast.python.ml.client.TensorFlowApis;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.tree.CAstSourcePositionMap.Position;
import com.ibm.wala.cfg.cdg.ControlDependenceGraph;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.Entrypoint;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.cfg.ExceptionPrunedCFG;
import com.ibm.wala.ipa.cfg.PrunedCFG;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.ISSABasicBlock;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSACFG;
import com.ibm.wala.ssa.SSAConditionalBranchInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAPhiInstruction;
import com.ibm.wala.ssa.SSASwitchInstruction;
import com.ibm.wala.ssa.SSAUnaryOpInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.Iterator2Iterable;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;

/**
 * The layer-build analysis behind the {@link PreconditionFailure#MAY_BUILD_LAYERS} safety precondition
 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1172 and
 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1224). A layer creates its variables on its first call, when its
 * {@code __call__} runs its {@code build}. Under {@code tf.function}, Keras builds a sublayer that a {@code call} invokes on every call
 * under {@code init_scope} during the first trace, and a retrace builds nothing, so such a {@code call} is safe to decorate. Three shapes
 * change behavior, and a function is refused only for one of them ({@link LayerBuildShape}):
 * <ol>
 * <li>{@link LayerBuildShape#CONSTRUCTED_IN_BODY}: the engine allocates an object of a class reaching {@code tf.keras.layers.Layer} or
 * {@code tf.keras.Model} through its Python bases, at an allocation site in the method or in a callee it reaches other than a layer's own
 * {@code __init__} or {@code build}, which set a layer up once, and the layer may create variables. Each trace then creates new variables.
 * A model always does, since its {@code __init__} creates Keras's step counters without {@code add_weight}. A layer does when its
 * {@code __init__}, or a call in the trace whose callee may be it, may reach {@code Layer.add_weight}, when such a call has no target the
 * engine resolves, or when it escapes: any use other than as a call's callee, such as an argument, a store, a return or a read of one of
 * its attributes, since code the walk doesn't see, such as a library's, may then call it, and a call through one of its bound methods, as
 * {@code layer.build(shape)}, has the method, not the layer, as its callee. A layer that creates none, such as one whose {@code call} only
 * computes with tensors, is constructed afresh on each trace harmlessly.</li>
 * <li>{@link LayerBuildShape#FIRST_CALL_ON_RETRACE}: a call whose callees may reach {@code Layer.add_weight} lies in a block of the method,
 * or of a program function it reaches, that is control dependent, transitively, on a branch or loop condition that can differ between
 * traces, and the branch decides whether the callee is first called: a trace can reach the branch without calling the callee, and an arm of
 * it leads to the exit without calling it either. The calls of one callee object are taken together, so a layer called on both arms of a
 * branch, or before it, isn't first called under it. The engine may cut, per calling context, the arm a guard rules out
 * (https://github.com/wala/ML/issues/1256), but a decorated function's traces span its contexts, so a call's targets and callee objects are
 * read over every node of its function that a trace of the same function object may run, the nodes reached from the decorated function's
 * nodes for one receiver and sharing the node's own receiver ({@link #getContexts(CGNode, Set, Map)}): a call that has no callee in a
 * context whose guard rules its arm out still groups with the same call's callees in another. Only the paths that return normally count,
 * since a trace that raises keeps no graph; but a call in an exception handler that returns normally is refused, since a retrace whose
 * protected code raises first calls it. The condition takes the same path on every trace when the engine shows it, as one constant in every
 * context or a tensor in every context (AutoGraph traces both arms of a tensor's branch), or when it is built only from constants, the
 * receiver, fields written only while their objects are set up in {@code __init__} or a layer's {@code build}, operators over these, a loop
 * over such an iterable, such as {@code self.blocks}, and {@code range} or {@code len} of them, followed back through the IR's def-use
 * chains. A tensor in one context or call and a Python value in another is a mix, which varies. Anything else, such as a parameter, a field
 * another method rebinds, another call's result, or a value the walk can't trace, may vary, and the method is refused. A layer chosen by
 * data rather than by control counts too: a call whose callee value may be more than one layer is refused unless a phi merges them under
 * branches that are fixed so, as {@code (self.a if flag else self.b)(x)} is refused for a parameter {@code flag}, even when each call
 * passes a constant, so that each context's callee value is one layer, since the contexts together make it two. One layer through a local
 * alias is one value. One allocation that may make several layers, as a comprehension does, counts as several unless a fixed key selects
 * one, as in {@code self.blocks[0]}; {@code self.blocks[i]} for a varying {@code i} is refused, in the method or in a function it calls.
 * The receiver choosing, as {@code self.d} does in a class constructed twice, is fixed, since each instance traces its own function.</li>
 * <li>{@link LayerBuildShape#COLLIDING_NAMES}: decorating the method names the variables built in its trace without the scopes of the
 * receiver and the layers enclosing it, so two sublayers that carry the same name build variables with the same names, and a save keyed by
 * name, such as to HDF5, fails or mixes weights (issue 1172). The method is refused only when a run reaching it may save or load weights by
 * name. A run is what one entry point of the call graph, such as a script, reaches, and it reaches the method when it reaches one of the
 * method's nodes. pytest runs every test it collects in one process, with shared imports, so every pytest test's entry point, and every
 * script holding a test, are one run. A node no entry point reaches may be in any run. A call in program code saves or loads by name when
 * its callee is read as an attribute, as {@code model.save_weights} is, or as a variable, as a function imported by name with
 * {@code from tensorflow.keras.models import load_model} is, under one of the names below. A name read as a variable may be the program's
 * own function, as a {@code load_model} the program defines is, so a call of one whose every target in the call graph is program code is
 * left to that code's own calls. The names are:
 * <ul>
 * <li>{@code init_from_checkpoint} or {@code Saver}, always.</li>
 * <li>{@code save}, {@code save_weights} or {@code save_model}, when its {@code save_format} is the constant {@code "h5"}, or
 * {@code "hdf5"} or {@code "keras"}, which {@code save_weights} reads as {@code "h5"}, or isn't a constant. A {@code save_weights} whose
 * {@code save_format} is the constant {@code "tf"} doesn't, since it then saves a checkpoint or raises. Otherwise, its path decides, even
 * under {@code "tf"} for {@code save} and {@code save_model}, which, measured on TensorFlow 2.9.3, save to HDF5 whenever the path's suffix
 * names it.</li>
 * <li>{@code load_weights}, when its {@code by_name} is passed and isn't the constant {@code False}. Otherwise, its path decides.</li>
 * <li>{@code load_model} or {@code ModelCheckpoint}, as its path decides.</li>
 * </ul>
 * The path is the {@code filepath} keyword, or else the first argument, or the second for {@code save_model}, whose first is the model. It
 * decides a save or a load by name when it may name an HDF5 file, which keys weights by name. A call passing no path, and no starred
 * argument that may supply one, saves or loads no Keras file, since Keras requires the path; {@code manager.save(checkpoint_number=n)} on a
 * {@code CheckpointManager} is one. A constant string ending in {@code .h5}, {@code .hdf5} or {@code .keras}, ignoring case, does, and any
 * other constant doesn't. A call of a {@code join} attribute, as {@code os.path.join(directory, "t.h5")} is, is decided by its last
 * argument. A string a {@code format} call fills from a constant template, as {@code "data/{}_nodes.npy".format(mode)} is, is decided by
 * the template's text after its last replacement field, when that text holds a suffix. Any other path may name one, such as a parameter, a
 * computed string or an f-string, and so may any path of a call that unpacks {@code **} keywords, which may pass any format too. So a
 * program that saves a SavedModel, as {@code model.save(os.path.join(directory, "m"))} does, or that sets weights by position with
 * {@code set_weights}, is not refused for the names. The sublayers are the layer objects reachable from the receiver through fields, at any
 * depth, told apart by the node allocating them, a constructor or a summary in its context, since the engine allocates a program layer's
 * bound methods in its constructor too. The receiver's own allocation is left out: its name is dropped with its scope. A sublayer's name is
 * the {@code name} argument of the call constructing it, or of the {@code __init__} call of a base that its class's {@code __init__} makes,
 * read as the constant strings of its points-to set, which holds a parameter's default too, unless that {@code __init__} forwards its own
 * {@code name} parameter and every constructing call passes one. A sublayer's variables are named under its parent's scope, the nearest
 * layer holding it, so only siblings may collide: two allocations under one parent that may carry the same constant name, whatever their
 * classes, or one allocation that may run more than once in a run, such as one in a loop or a comprehension, in a function invoked from two
 * sites that one program run reaches, or in the {@code build} of a layer that has more than one instance, unless each run is named apart. A
 * run is named apart when its one constructing call runs once per iteration of the one loop whose index fills its name,
 * {@code "h{}".format(i)} for {@code i in range(n)}, or once per run of a parent's {@code __init__} or {@code build} whose layers are named
 * apart in turn or carry unique names from Keras. The receiver must be one object: decorating the method drops its scope, so two receivers'
 * sublayers collide. Two templates under one parent may fill a name alike, as {@code "h{}"} and {@code "h1{}"} do with {@code h10}, and
 * refuse. A sublayer's parent is the layer holding it; Keras scopes it under the layer whose {@code __call__} first builds it, which is the
 * same whenever a layer is called by its holder, but not for a layer passed to another's {@code call} and built there. Any other name that
 * is not one constant string may collide with any other and refuses. A sublayer constructed without a name, or with {@code None}, gets one
 * from Keras, its class's in snake case, as {@code dense}, or that with {@code _<n>} appended; Keras counts only the names it makes, so a
 * sibling's constant name, or a name a sibling's template fills, may be one of them, which refuses. It counts them per graph, so one
 * constructed during the trace, as a sublayer's lazily run {@code build} does, may take the name of a sibling constructed before it, which
 * refuses. The front end reads an f-string as the one constant string of its source text, opening quote included, which counts as computed
 * until the engine reads it so (wala/ML#1231). A constructing call that unpacks {@code **} keywords, as {@code Dense(**config)} does, may
 * pass any name, which counts as computed too, and so does a base's {@code __init__} call unpacking anything but the calling
 * {@code __init__}'s own {@code **kwargs}: {@code super().__init__(**kwargs)} forwards only the keywords the constructing call passed,
 * which are read there.</li>
 * </ol>
 * A call with no targets in the call graph, such as one on a layer read from a dictionary under a computed key
 * (https://github.com/wala/ML/issues/1222), is invisible to {@link #mayBuildLayers(CGNode)} and to every shape here. A Keras model's
 * {@code call} is exempt: decorating it drops the enclosing scopes from its weights' names too, but the save succeeds, whether or not the
 * model is nested in another one. A function that is no instance method, such as a training step or a helper, is checked for the first two
 * shapes (issue 1122): one that constructs a layer, or first calls one under a varying condition, raises as a method does. It has no
 * receiver, so no parameter is fixed as a receiver is, and one decorated function serves every call. A layer passed to it, or read from an
 * object passed to it, is first called in the first trace only when every call passes the same object, so a parameter varies when the
 * function's nodes show it more than one object, or one that may be several ({@link #mayReceiveSeveral(Set, int)}). A parameter that every
 * call passes one object is that object on every trace, but nothing read from it by a loop or a key is taken as fixed, as nothing is for a
 * callee's parameter. Such a function is exempt from the third shape: it runs inside no layer's name scope, and a model it calls enters its
 * own scope inside the trace. That is optimistic for a helper called inside a layer's {@code call}, whose scope decorating the helper
 * drops. A function defined in another one is defined anew by each call of that function, so a layer it reads from a variable that each
 * such call binds once is one layer for each function object, as a receiver's is for each instance, however many objects the calls bind
 * ({@link #readsEnclosingBinding(CGNode, int)}). That holds for the function defined, not for the one defining it: a trace that runs the
 * defining function binds the variable again on each call, so a layer that is passed to the traced function and read through the variable
 * is refused as one called directly is ({@link #getVaryingParameters(Set, Set, boolean)}).
 * <p>
 * Every type fact comes from the engine. {@link TensorFlowApis} names the call of {@code tensorflow.keras.layers.Layer.add_weight} both in
 * a program layer's {@code build} and in the engine's summary of a built-in layer's first call (wala/ML#1145). The latter lies inside a
 * TensorFlow library node, so the walk of {@link Util#reachesInstruction(CallGraph, CGNode, java.util.function.BiPredicate, boolean)} tests
 * library nodes too. An object's class is {@link com.ibm.wala.cast.python.util.Util#allocatedClass(InstanceKey)} (wala/ML#1165), whose
 * bases {@link Function#getClassAndBaseNames(IClassHierarchy, com.ibm.wala.types.TypeReference)} walks transitively, through every declared
 * Python base and every superclass, for the engine's modeled {@code tf.keras.layers.Layer} and {@code tf.keras.Model}. The class
 * hierarchy's own subtype test would not do: the engine records a single superclass per class, so {@code class Net(Mixin, tf.keras.Model)}
 * would read as no model in either order of bases. In the engine's model, unlike at run time, {@code Model} does not extend {@code Layer},
 * so the walk tells a model from a layer. Allocation sites, points-to sets, field keys, call sites, and the control dependence of a node's
 * own control-flow graph are WALA's, and whether a node is program code is the engine's ({@link CallTargets#isProgramCode(CGNode)}); the
 * conditions, names and counts over them, and which calls key weights by name, are this analysis's logic.
 */
class LayerBuildAnalysis {

	/**
	 * A reason a function is refused: the shape and a description of where it occurs.
	 *
	 * @param shape The shape.
	 * @param detail A description of the occurrence, for a status message.
	 */
	record Verdict(LayerBuildShape shape, String detail) {
	}

	/**
	 * The names a sublayer may carry.
	 *
	 * @param constants The constant names it may carry.
	 * @param templates The templates of the names it may carry that a loop's index fills ({@link #getIndexedName(CGNode, int)}).
	 * @param computed True iff it may carry a name that is neither one constant string nor filled from a loop's index.
	 */
	private record Names(Set<String> constants, Set<String> templates, boolean computed) {

		/**
		 * True iff the sublayer may carry a name at all, rather than one Keras makes unique.
		 *
		 * @return True iff a constant or indexed name may be given.
		 */
		boolean named() {
			return !this.constants.isEmpty() || !this.templates.isEmpty();
		}
	}

	/**
	 * A name filled from a loop's index, as {@code "h{}".format(i)} in {@code for i in range(n)} is.
	 *
	 * @param template The string constant formatted, with one {@code {}} field.
	 * @param index The {@code next} call defining the loop's index.
	 */
	private record IndexedName(String template, PythonInvokeInstruction index) {
	}

	/**
	 * The layers reachable from a method's receiver through fields, by the node allocating them, and the parent of each: the nearest layer
	 * holding it, by its allocating node, or {@code null} for the receiver, whose own scope a decorated method drops.
	 *
	 * @param objects The sublayers' objects by the node allocating them.
	 * @param parents The parents of each sublayer, by the node allocating it.
	 */
	/**
	 * Where an object is allocated: the allocating node, standing for the function's own contexts as one, and the allocation site within
	 * it. Two sites of one node are two allocators (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1375), and one
	 * site reached in several of the function's contexts is one
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1371).
	 *
	 * @param node The allocating node.
	 * @param site The allocation site in {@code node}.
	 */
	private record Allocator(CGNode node, NewSiteReference site) {
	}

	private record Sublayers(Map<CGNode, Set<InstanceKey>> objects, Map<CGNode, Set<CGNode>> parents) {
	}

	private static final ILog LOG = getLog(LayerBuildAnalysis.class);

	/**
	 * The engine's modeled {@code tf.keras.layers.Layer} and {@code tf.keras.Model}, which a layer's class reaches through its bases.
	 */
	private static final Set<TypeName> KERAS_TYPE_NAMES = Set.of(KERAS_LAYER_TYPE.getName(), KERAS_MODEL_TYPE.getName());

	/** The fully-qualified name of {@code Layer.add_weight}, as the engine names it ({@link TensorFlowApis}). */
	private static final String ADD_WEIGHT_API = "tensorflow.keras.layers.Layer.add_weight";

	/** The keyword the front end gives a {@code **} argument of a call, the string of its missing keyword name. */
	private static final String UNPACKED_KEYWORDS = String.valueOf((Object) null);

	/** The keyword of a layer's name. */
	private static final String NAME_KEYWORD = "name";

	/** The string method that fills a template's fields, as {@code "h{}".format(i)} does. */
	private static final String FORMAT_METHOD_NAME = "format";

	/** The builtins whose result is the same on every trace when their arguments are, including those a {@code for} loop is lowered to. */
	private static final Set<String> FIXED_BUILTIN_NAMES = Set.of("iter", "len", "next", "range");

	/** The attributes whose call keys weights by name whatever its arguments: TensorFlow's checkpoint initializer and saver. */
	private static final Set<String> NAME_KEYED_CALL_NAMES = Set.of("init_from_checkpoint", "Saver");

	/** The attributes whose call saves a model or its weights in the format its {@code save_format} gives, or else its path's. */
	private static final Set<String> SAVE_CALL_NAMES = Set.of("save", "save_weights", "save_model");

	/** The saving function whose first argument is the model and whose second is the path. */
	private static final String SAVE_MODEL_FUNCTION_NAME = "save_model";

	/** The method saving a model's weights, which raises rather than save to HDF5 under the {@code "tf"} format. */
	private static final String SAVE_WEIGHTS_METHOD_NAME = "save_weights";

	/** The method loading a model's weights, by name when its {@code by_name} says so, or else as its path's format does. */
	private static final String LOAD_WEIGHTS_METHOD_NAME = "load_weights";

	/** The attributes whose call loads or saves a model in its path's format. */
	private static final Set<String> PATH_FORMAT_CALL_NAMES = Set.of("load_model", "ModelCheckpoint");

	/** The keyword of a save's or a load's path. */
	private static final String FILEPATH_KEYWORD = "filepath";

	/** The keyword of a save's format. */
	private static final String SAVE_FORMAT_KEYWORD = "save_format";

	/** The format saving weights as a checkpoint, which keys nothing by name. */
	private static final String TF_FORMAT = "tf";

	/**
	 * The formats, lower-cased, saving a model or its weights to HDF5, which keys them by name, as Keras's {@code save_weights} reads them.
	 */
	private static final Set<String> HDF5_FORMATS = Set.of("h5", "hdf5", "keras");

	/** The keyword of whether {@code load_weights} matches weights by name. */
	private static final String BY_NAME_KEYWORD = "by_name";

	/** The function joining a path's parts, {@code os.path.join}, whose last part names the file. */
	private static final String JOIN_FUNCTION_NAME = "join";

	/** The keyword the front end puts before a global variable's name. */
	private static final String GLOBAL_PREFIX = "global ";

	/** The suffixes, lower-cased, of a path that Keras saves to or loads from as HDF5. */
	private static final List<String> HDF5_SUFFIXES = List.of(".h5", ".hdf5", ".keras");

	/**
	 * The fields of each object, by object, of each pointer analysis. Built once per pointer analysis, since every method's sublayer walk
	 * reads it; concurrent because functions may be processed in parallel.
	 */
	private static final Map<PointerAnalysis<InstanceKey>, Map<InstanceKey, Set<InstanceFieldPointerKey>>> fieldIndexCache = new ConcurrentHashMap<>();

	/**
	 * The entry points reaching each node, by node, of each call graph ({@link #getEntryPointsReaching(CallGraph)}). Built once per call
	 * graph; concurrent because functions may be processed in parallel.
	 */
	private static final Map<CallGraph, Map<CGNode, BitSet>> entryPointsCache = new ConcurrentHashMap<>();

	/**
	 * The calls saving or loading weights by name in the program of each call graph ({@link #getNameKeyedCalls()}). Built once per call
	 * graph, deciding each method once; concurrent because functions may be processed in parallel.
	 */
	private static final Map<CallGraph, Map<CGNode, String>> nameKeyedCallsCache = new ConcurrentHashMap<>();

	/**
	 * The entry points of each call graph that pytest runs in one process ({@link #getTestRun()}). Built once per call graph; concurrent
	 * because functions may be processed in parallel.
	 */
	private static final Map<CallGraph, BitSet> testRunCache = new ConcurrentHashMap<>();

	/** The call graph, whose successors the walk follows. */
	private final CallGraph callGraph;

	/** The call-graph builder, which the engine asks for the APIs a call invokes, the receiver's objects and the class hierarchy. */
	private final PythonSSAPropagationCallGraphBuilder builder;

	/** Whether each node may reach {@code Layer.add_weight}, memoized. */
	private final Map<CGNode, Boolean> reachesAddWeight = new HashMap<>();

	/** Whether each node may run more than once, memoized; a node being decided reads as running more than once, as recursion may. */
	private final Map<CGNode, Boolean> runsMoreThanOnce = new HashMap<>();

	/** The objects each node's receiver may be ({@link #getReceivers(CGNode)}), memoized. */
	private final Map<CGNode, Set<InstanceKey>> receiverObjects = new HashMap<>();

	/** The pointer keys the tensor-type analysis types as tensors, which the engine publishes ({@link Util#computeTensorTypedOrigins}). */
	private final Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys;

	/** Which fields are written only while their objects are set up, for {@link #isFixed(CGNode, int)}; created on first use. */
	private ReboundStateReadAnalysis reboundState;

	/**
	 * The variables, as (name, defining scope), that each call of the function defining them binds once ({@link #isBoundOnce(Pair)});
	 * created on first use.
	 */
	private Set<Pair<String, String>> boundOnce;

	/**
	 * Creates the analysis.
	 *
	 * @param callGraph The call graph.
	 * @param builder The call-graph builder.
	 * @param tensorTypedKeys The pointer keys the tensor-type analysis types as tensors.
	 */
	LayerBuildAnalysis(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder,
			Map<PointerKey, Set<TensorOrigin>> tensorTypedKeys) {
		this.callGraph = callGraph;
		this.builder = builder;
		this.tensorTypedKeys = tensorTypedKeys;
	}

	/**
	 * Releases the field index of each pointer analysis, and the entry points reaching each node, the calls keying weights by name and the
	 * entry points of pytest's run of each call graph.
	 */
	static void clearCaches() {
		fieldIndexCache.clear();
		entryPointsCache.clear();
		nameKeyedCallsCache.clear();
		testRunCache.clear();
	}

	/**
	 * True iff {@code node}, transitively over its call-graph successors, may call {@code Layer.add_weight}, whether in a program body or
	 * in a TensorFlow library node.
	 *
	 * @param node The call-graph node to check.
	 * @return True iff a layer's variable creation may be reachable from {@code node}.
	 */
	boolean mayBuildLayers(CGNode node) {
		return Util.reachesInstruction(this.callGraph, node, (n, instruction) -> instruction instanceof SSAAbstractInvokeInstruction invoke
				&& TensorFlowApis.of(this.builder, n, invoke).contains(ADD_WEIGHT_API), true);
	}

	/**
	 * Whether {@code node}'s receiver, the {@code self} of an instance method, is a Keras model: true iff the engine allocated every object
	 * the receiver may be by a constructor of a class reaching {@code tf.keras.Model} through its Python bases, false iff it allocated
	 * every one by a constructor of another class, and {@code null}, unknown, otherwise. Unknown covers a receiver with an object of
	 * unknown class, one mixing models with other objects, one with no object, and a function that is no instance method. A base the engine
	 * does not model is not recorded, so a class reaching no model may still be one; it reads as no model, and its method is refused, which
	 * is the conservative side.
	 *
	 * @param node The call-graph node to check.
	 * @param method True iff the function is an instance method whose second parameter slot is the receiver its calls bind.
	 * @return True iff the receiver is a Keras model, false iff it is not, {@code null} if unknown.
	 */
	Boolean receiverIsModel(CGNode node, boolean method) {
		if (!method)
			return null;

		IR ir = node.getIR();

		if (ir == null)
			return null;

		// Parameter value numbers: slot 0 is the function object itself; slot 1 is the receiver of an instance method.
		int[] parameters = ir.getSymbolTable().getParameterValueNumbers();

		if (parameters.length < 2)
			return null;

		IClassHierarchy classHierarchy = this.builder.getClassHierarchy();

		if (classHierarchy.lookupClass(KERAS_MODEL_TYPE) == null)
			return null;

		PointerKey receiver = this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, parameters[1]);
		boolean anyModel = false;
		boolean anyOther = false;

		for (InstanceKey instanceKey : this.getPointerAnalysis().getPointsToSet(receiver)) {
			Optional<IClass> allocatedClass = allocatedClass(instanceKey);

			// An object of unknown class may be a model or not.
			if (allocatedClass.isEmpty())
				return null;

			if (Function.getClassAndBaseNames(classHierarchy, allocatedClass.get().getReference()).contains(KERAS_MODEL_TYPE.getName()))
				anyModel = true;
			else
				anyOther = true;
		}

		// No object, or models mixed with other objects, is unknown.
		if (anyModel == anyOther)
			return null;

		return anyModel;
	}

	/**
	 * True iff the function of {@code nodes} takes a receiver whatever its first parameter is named: at each of its nodes, the second
	 * parameter slot holds only instances of the class declaring the function ({@link #isReceiver(CGNode, int)}). A method declared as
	 * {@code def call(this, x)} does. A {@code staticmethod} passed a layer of another class doesn't, nor does a {@code classmethod}, whose
	 * slot holds the class.
	 *
	 * @param nodes The function's nodes.
	 * @return True iff the second parameter slot of every node holds the function's receiver.
	 */
	boolean hasReceiver(Set<CGNode> nodes) {
		for (CGNode node : nodes) {
			IR ir = node.getIR();

			if (ir == null)
				return false;

			int[] parameters = ir.getSymbolTable().getParameterValueNumbers();

			if (parameters.length < 2 || !this.isReceiver(node, parameters[1]))
				return false;
		}

		return !nodes.isEmpty();
	}

	/**
	 * The shape of layer building, if any, for which the function of {@code nodes} is refused, checked in the order of
	 * {@link LayerBuildShape}'s constants. A function that is no instance method has no receiver, so it isn't checked for a function its
	 * receivers share, nor for {@link LayerBuildShape#COLLIDING_NAMES}, which reads the sublayers its receiver holds.
	 *
	 * @param nodes The call-graph nodes of a function that may build a layer.
	 * @param method True iff the function is an instance method.
	 * @return The first shape that holds, with where it occurs, or empty if none does.
	 */
	Optional<Verdict> getShape(Set<CGNode> nodes, boolean method) {
		Set<CGNode> traced = this.getTracedNodes(nodes);
		Optional<Verdict> ret = this.findConstruction(traced);

		if (ret.isEmpty() && method)
			ret = this.findSharedFunction(nodes);

		if (ret.isEmpty())
			ret = this.findConditionalBuild(nodes, traced, method);

		if (ret.isEmpty() && method)
			ret = this.findCollidingNames(nodes);

		return ret;
	}

	/**
	 * The nodes a trace of the method of {@code nodes} runs: those nodes and every node they transitively call, except the subtrees of a
	 * layer's own {@code __init__} and {@code build} ({@link #isLayerSetUp(CGNode)}), which set the layer up once, the latter under
	 * {@code init_scope}.
	 *
	 * @param nodes The method's nodes.
	 * @return The nodes the method's trace runs.
	 */
	private Set<CGNode> getTracedNodes(Set<CGNode> nodes) {
		Set<CGNode> ret = new LinkedHashSet<>(nodes);
		Deque<CGNode> worklist = new ArrayDeque<>(nodes);

		while (!worklist.isEmpty())
			for (Iterator<CGNode> succNodes = this.callGraph.getSuccNodes(worklist.remove()); succNodes.hasNext();) {
				CGNode next = succNodes.next();

				if (!this.isLayerSetUp(next) && ret.add(next))
					worklist.add(next);
			}

		return ret;
	}

	/**
	 * Finds an allocation of a layer or a model that may create variables ({@link #mayCreateVariables(InstanceKey, Set)}) at a site in one
	 * of {@code traced}.
	 *
	 * @param traced The nodes a trace runs ({@link #getTracedNodes(Set)}).
	 * @return {@link LayerBuildShape#CONSTRUCTED_IN_BODY} with the class allocated, or empty if no traced node allocates a layer that may
	 *         create variables.
	 */
	private Optional<Verdict> findConstruction(Set<CGNode> traced) {
		for (CGNode node : traced) {
			IR ir = node.getIR();

			if (ir == null)
				continue;

			for (SSAInstruction instruction : Iterator2Iterable.make(ir.iterateNormalInstructions()))
				if (instruction instanceof SSANewInstruction allocation) {
					InstanceKey instanceKey = this.getPointerAnalysis().getHeapModel().getInstanceKeyForAllocation(node,
							allocation.getNewSite());

					// An allocation whose object the engine doesn't name may be a layer.
					if (instanceKey == null)
						return Optional.of(new Verdict(LayerBuildShape.CONSTRUCTED_IN_BODY,
								"an object it allocates in `" + getFunctionName(node) + "` can't be determined"));

					Optional<IClass> allocatedClass = allocatedClass(instanceKey);

					// A model's `__init__` creates Keras's step counters as variables, without `add_weight`.
					if (allocatedClass.isPresent() && this.isLayerClass(allocatedClass.get().getReference())
							&& (this.isModelClass(allocatedClass.get().getReference()) || this.mayCreateVariables(instanceKey, traced)))
						return Optional.of(new Verdict(LayerBuildShape.CONSTRUCTED_IN_BODY,
								"it constructs `" + getSimpleName(allocatedClass.get().getName()) + "`"));
				}
		}

		return Optional.empty();
	}

	/**
	 * True iff {@code layer}, a layer constructed in a trace, may create variables: its {@code __init__}, which the trace runs, or a call
	 * in one of {@code traced} whose callee may be it, which runs its {@code __call__} and so its {@code build} and {@code call}, may reach
	 * {@code Layer.add_weight}, or such a call has no target the engine resolves. A layer that escapes may too: any use other than as a
	 * call's callee, such as an argument, a store, as {@code tf.keras.Sequential([layer])} makes, a return or a read of one of its
	 * attributes, may let code the walk doesn't see, such as a library's, call it, and a call through one of its bound methods, as
	 * {@code layer.build(shape)}, has the method as its callee. A use in one of the layer's own methods, where the front end may store
	 * {@code self} while laying out a frame, is not an escape, so such a method passing {@code self} on, as {@code TimeDistributed(self)}
	 * would in its {@code call}, is a known gap.
	 *
	 * @param layer The layer's object.
	 * @param traced The nodes a trace runs ({@link #getTracedNodes(Set)}).
	 * @return True iff constructing {@code layer} on each trace may create new variables on each.
	 */
	private boolean mayCreateVariables(InstanceKey layer, Set<CGNode> traced) {
		for (CGNode node : traced) {
			// The trace runs the layer's `__init__`, which `getTracedNodes` leaves out as setting a layer up.
			for (Iterator<CGNode> succNodes = this.callGraph.getSuccNodes(node); succNodes.hasNext();) {
				CGNode next = succNodes.next();

				if (getFunctionName(next).equals(PythonTypes.INIT_METHOD_NAME) && this.isLayerSetUp(next)
						&& this.receives(next, layer, true) && this.reachesAddWeight(next))
					return true;
			}

			IR ir = node.getIR();

			if (ir == null)
				continue;

			for (SSAInstruction instruction : Iterator2Iterable.make(ir.iterateNormalInstructions())) {
				if (instruction instanceof SSAAbstractInvokeInstruction call && this.getCallees(node, call).contains(layer)) {
					Set<CGNode> targets = this.callGraph.getPossibleTargets(node, call.getCallSite());

					if (targets.isEmpty() || targets.stream().anyMatch(this::reachesAddWeight))
						return true;
				}

				// Only program code: a summary, such as the constructor that passes the new layer to its `__init__`, is the engine's model.
				// The layer's own methods, whose variable creation the calls on it reach, may store their `self` as the front end lays out
				// a frame.
				if (node.getMethod() instanceof AstMethod && !this.receives(node, layer, false) && this.escapes(node, instruction, layer))
					return true;
			}
		}

		return false;
	}

	/**
	 * True iff {@code instruction} uses {@code object} other than as the callee of a call, such as an argument, a store, a return or a read
	 * of one of its attributes.
	 *
	 * @param node The node of {@code instruction}.
	 * @param instruction An instruction of {@code node}.
	 * @param object An object.
	 * @return True iff a use of {@code instruction} other than a call's callee value may be {@code object}.
	 */
	private boolean escapes(CGNode node, SSAInstruction instruction, InstanceKey object) {
		for (int i = instruction instanceof SSAAbstractInvokeInstruction ? 1 : 0; i < instruction.getNumberOfUses(); i++)
			for (InstanceKey instanceKey : this.getPointerAnalysis()
					.getPointsToSet(this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, instruction.getUse(i))))
				if (instanceKey.equals(object))
					return true;

		return false;
	}

	/**
	 * True iff the class {@code type} names reaches {@code tf.keras.Model} through its bases.
	 *
	 * @param type A class.
	 * @return True iff the class is a model.
	 */
	private boolean isModelClass(TypeReference type) {
		return Function.getClassAndBaseNames(this.builder.getClassHierarchy(), type).contains(KERAS_MODEL_TYPE.getName());
	}

	/**
	 * True iff {@code object} may be the receiver, the {@code self}, of {@code node}, an instance method, or {@code unknown} when the node
	 * has no IR or no receiver.
	 *
	 * @param node A node of an instance method.
	 * @param object An object.
	 * @param unknown The answer when the node's receiver can't be read.
	 * @return True iff the receiver's points-to set holds {@code object}.
	 */
	private boolean receives(CGNode node, InstanceKey object, boolean unknown) {
		IR ir = node.getIR();

		if (ir == null)
			return unknown;

		// Parameter value numbers: slot 0 is the function object itself; slot 1 is the receiver of an instance method.
		int[] parameters = ir.getSymbolTable().getParameterValueNumbers();

		if (parameters.length < 2)
			return unknown;

		for (InstanceKey instanceKey : this.getPointerAnalysis()
				.getPointsToSet(this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, parameters[1])))
			if (instanceKey.equals(object))
				return true;

		return false;
	}

	/**
	 * Finds a method called unbound, with its receiver among the arguments, as {@code Block.project(a, x)}, on more than one receiver. Each
	 * instance traces its own function only when the method is called bound to it ({@link #isCalledBound(CGNode)}); called unbound, it
	 * shares one function among its receivers, so a retrace with another receiver first calls that receiver's layers.
	 *
	 * @param nodes The method's nodes.
	 * @return {@link LayerBuildShape#FIRST_CALL_ON_RETRACE}, or empty if the method is called bound, or on one receiver.
	 */
	private Optional<Verdict> findSharedFunction(Set<CGNode> nodes) {
		if (this.isCalledBound(nodes))
			return Optional.empty();

		if (this.mayReceiveSeveral(nodes, 1))
			return Optional.of(new Verdict(LayerBuildShape.FIRST_CALL_ON_RETRACE,
					"it's called unbound on several receivers, which share one function"));

		return Optional.empty();
	}

	/**
	 * True iff every call of the method of {@code nodes} from program code binds its receiver ({@link #isCalledBound(CGNode)}).
	 *
	 * @param nodes A method's nodes.
	 * @return True iff each call of each node from program code is bound to its receiver.
	 */
	boolean isCalledBound(Set<CGNode> nodes) {
		return nodes.stream().allMatch(this::isCalledBound);
	}

	/**
	 * True iff every call of {@code node} from program code binds its receiver, as {@code a.project(x)} does, rather than passing it among
	 * the arguments, as {@code Block.project(a, x)} does, and as a call of a {@code staticmethod} through an instance does. The engine
	 * publishes which per call ({@link CallTargets#parameterBoundTargets}). A call from the engine's summaries, such as a layer's
	 * {@code __call__} calling its {@code call}, binds it. That is optimistic for a library function that forwards a method as a plain
	 * function, as {@code functools.partial} or a {@code Dataset.map} callback may, which passes the receiver unbound.
	 *
	 * @param node A method's node.
	 * @return True iff each call of the node from program code is bound to its receiver.
	 */
	private boolean isCalledBound(CGNode node) {
		for (CGNode caller : Iterator2Iterable.make(this.callGraph.getPredNodes(node))) {
			if (CallTargets.isProgramCode(caller)) {
				if (!this.callsBound(caller, node, node, false))
					return false;

				continue;
			}

			// The engine's code forwards a call of program code here. It binds a receiver unless the engine reports that it forwards the
			// arguments alone, which it does for a static method called through an instance.
			for (CGNode origin : Iterator2Iterable.make(this.callGraph.getPredNodes(caller)))
				if (CallTargets.isProgramCode(origin) && !this.callsBound(origin, caller, node, true))
					return false;
		}

		return true;
	}

	/**
	 * True iff each call in {@code caller} of {@code callee} binds a receiver before the arguments {@code method} takes, per
	 * {@link CallTargets#parameterBoundTargets}.
	 *
	 * @param caller A program function's node.
	 * @param callee The node the calls target: {@code method}, or the engine's code forwarding to it.
	 * @param method A method's node.
	 * @param unreported What a call for which the engine reports no binding of {@code method} counts as.
	 * @return True iff no call of {@code callee} in {@code caller} passes {@code method} its arguments alone.
	 */
	private boolean callsBound(CGNode caller, CGNode callee, CGNode method, boolean unreported) {
		for (CallSiteReference site : Iterator2Iterable.make(this.callGraph.getPossibleSites(caller, callee)))
			for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(site)) {
				Boolean bound = call instanceof PythonInvokeInstruction invoke
						? CallTargets.parameterBoundTargets(this.builder, caller, invoke).get(method)
						: null;

				if (bound == null ? !unreported : !bound)
					return false;
			}

		return true;
	}

	/**
	 * Finds a call that may build a layer under a condition that can differ between traces, in a program function among {@code traced}.
	 *
	 * @param nodes The function's nodes.
	 * @param traced The nodes a trace runs ({@link #getTracedNodes(Set)}).
	 * @param method True iff the function is an instance method.
	 * @return {@link LayerBuildShape#FIRST_CALL_ON_RETRACE} with the call's position, or empty if every call that may build a layer runs
	 *         under conditions that are fixed across traces.
	 */
	private Optional<Verdict> findConditionalBuild(Set<CGNode> nodes, Set<CGNode> traced, boolean method) {
		Map<CGNode, Set<Integer>> varying = this.getVaryingParameters(nodes, traced, method);
		Map<CGNode, Set<CGNode>> roots = this.getTraceRoots(nodes);

		for (CGNode node : traced) {
			// Only program code: a summary's branches, such as `__call__`'s test of whether the layer is built, are the engine's model.
			if (!(node.getMethod() instanceof AstMethod))
				continue;

			IR ir = node.getIR();

			if (ir == null)
				continue;

			// The engine may cut, per context, the arm a guard rules out, so a call's facts are read over the contexts a trace of the
			// same function object may run.
			Set<CGNode> contexts = this.getContexts(node, nodes, roots);
			List<CallSiteReference> sites = new ArrayList<>();

			for (CallSiteReference site : Iterator2Iterable.make(ir.iterateCallSites()))
				if (contexts.stream()
						.anyMatch(context -> this.callGraph.getPossibleTargets(context, site).stream().anyMatch(this::reachesAddWeight)))
					sites.add(site);

			if (sites.isEmpty())
				continue;

			PrunedCFG<SSAInstruction, ISSABasicBlock> cfg;
			ControlDependenceGraph<ISSABasicBlock> controlDependence;

			try {
				// A trace that raises builds no graph, so only the paths that return normally count: the control-flow graph without
				// exceptional edges, restricted to the blocks that reach the exit.
				cfg = ExceptionPrunedCFG.make(ir.getControlFlowGraph());
				controlDependence = new ControlDependenceGraph<>(cfg);
			} catch (RuntimeException e) {
				// Without the control dependence, the call may run under any condition.
				LOG.warn("Can't compute the control dependence of " + node + ".", e);
				return Optional.of(new Verdict(LayerBuildShape.FIRST_CALL_ON_RETRACE,
						"the conditions of its calls in `" + getFunctionName(node) + "` can't be determined"));
			}

			// The blocks calling each callee object, since a layer is first called by whichever of its calls a trace reaches first. A call
			// groups by its callees in every context, so one in an arm a context's guard rules out still groups with the calls of the
			// layer it calls in another. A call whose callee the engine names in no context is its own group.
			Map<Object, Set<ISSABasicBlock>> callingBlocks = new LinkedHashMap<>();
			Map<Object, SSAAbstractInvokeInstruction> firstCalls = new HashMap<>();

			for (CallSiteReference site : sites)
				for (SSAAbstractInvokeInstruction call : ir.getCalls(site)) {
					ISSABasicBlock block = ir.getControlFlowGraph().getBlockForInstruction(call.iIndex());

					// A call on no path that returns normally builds nothing a trace keeps. A call in an exception handler that returns
					// normally does: a retrace whose protected code raises, as a layer does for an input it wasn't built for, first calls
					// it.
					if (!cfg.containsNode(block)) {
						if (reachesExitNormally(ir.getControlFlowGraph(), block))
							return Optional.of(new Verdict(LayerBuildShape.FIRST_CALL_ON_RETRACE, "its call at "
									+ describePosition(node, call) + " runs in an exception handler, which a retrace may reach"));

						continue;
					}

					// A layer passed to the function, or read from an object passed to it, may be another on each call, which the engine
					// shows only across the nodes of the function receiving it, one per call site, not within one. So may one that a
					// function defined in the function reads from a variable bound to such a value.
					if (readsVarying(node, call.getUse(0), varying))
						return Optional.of(new Verdict(LayerBuildShape.FIRST_CALL_ON_RETRACE, "its call at " + describePosition(node, call)
								+ " calls a layer passed to it, which may differ on a retrace"));

					// A callee chosen among several layers by a value that may differ between traces may first call one on a retrace.
					if (!this.isSelectedFixedly(node, contexts, call.getUse(0), ir, cfg, controlDependence, nodes.contains(node),
							new HashSet<>()))
						return Optional.of(new Verdict(LayerBuildShape.FIRST_CALL_ON_RETRACE,
								"its call at " + describePosition(node, call) + " may call a different layer on a retrace"));

					// A method called through its class, as `Block.project(blk, x)`, takes its receiver as its first argument, which then
					// chooses the layers it calls, as a bound call's callee value does. One read from a varying parameter makes the
					// method's
					// receiver vary in turn (`getVaryingParameters`), so its calls are refused there.
					if (call instanceof PythonInvokeInstruction invoke && this.passesReceiverUnbound(node, invoke)
							&& (invoke.getNumberOfPositionalParameters() < 2 || invoke.firstStarredPosition() == 1
									|| !this.isReceiverSelectedFixedly(node, invoke.getUse(1))))
						return Optional.of(new Verdict(LayerBuildShape.FIRST_CALL_ON_RETRACE,
								"its call at " + describePosition(node, call) + " may pass a different receiver on a retrace"));

					for (Object callee : this.getCallees(contexts, call)) {
						callingBlocks.computeIfAbsent(callee, k -> new LinkedHashSet<>()).add(block);
						firstCalls.putIfAbsent(callee, call);
					}
				}

			for (Map.Entry<Object, Set<ISSABasicBlock>> entry : callingBlocks.entrySet()) {
				Set<ISSABasicBlock> blocks = entry.getValue();
				Set<ISSABasicBlock> reachedFirst = getReachedAvoiding(cfg, cfg.entry(), blocks, false);
				Set<ISSABasicBlock> leaveWithout = getReachedAvoiding(cfg, cfg.exit(), blocks, true);

				// A controlling branch decides the first call when a trace can reach it without the call and leave it on a path to the exit
				// that avoids the call: one trace may then call the layer and another not. A branch whose every arm calls it decides
				// nothing.
				for (ISSABasicBlock block : blocks)
					for (ISSABasicBlock controller : getControllers(controlDependence, block))
						if (reachedFirst.contains(controller) && anySuccessorIn(cfg, controller, leaveWithout)
								&& this.varies(node, controller, ir))
							return Optional.of(new Verdict(LayerBuildShape.FIRST_CALL_ON_RETRACE,
									"its call at " + describePosition(node, firstCalls.get(entry.getKey()))
											+ " runs under a condition that can differ between traces"));
			}
		}

		return Optional.empty();
	}

	/**
	 * True iff {@code callee}, a call's callee value, calls the same layer on every trace: the engine allocates at most one object it may
	 * be over {@code contexts} ({@link #getContexts(CGNode, Set, Map)}), a layer or another, such as a bound method of an object holding
	 * one, told apart by allocating node and allocation site, and not several, or it is read by a fixed selection
	 * ({@link #isReadFixedly(CGNode, int)}), or it merges several at a phi whose choosing branches are fixed
	 * ({@link #varies(CGNode, ISSABasicBlock, IR)}) and each of whose operands is selected fixedly in turn, or it reads a field only set up
	 * ({@link #readsSetUpField(CGNode, int)}), or, in the function itself, a variable that the function enclosing it binds once
	 * ({@link #readsEnclosingBinding(CGNode, int)}). A value that may be several layers and that no phi selects, such as an element holding
	 * several, or a field another method rebinds, has no selecting value the engine shows fixed, so it isn't. A single layer called through
	 * a local alias is the same value and is. The objects are read over every context because the engine may cut, per context, the arm a
	 * guard rules out: {@code (self.a if flag else self.b)(x)} with {@code flag} constant at each call is one layer in each context but two
	 * across them, and goes to the check of its phi's branch.
	 *
	 * @param node The node of {@code callee}.
	 * @param contexts The nodes whose objects for {@code callee} are read, {@code node} among them.
	 * @param callee A value number of {@code node}.
	 * @param ir The node's IR.
	 * @param cfg The node's control-flow graph, without exceptional edges.
	 * @param controlDependence The control dependence graph of {@code cfg}.
	 * @param own Whether {@code node} is a node of the function itself, not of a function it reaches.
	 * @param seen The values already visited, along a cycle of phis.
	 * @return True iff the value is one layer on every trace.
	 */
	private boolean isSelectedFixedly(CGNode node, Set<CGNode> contexts, int callee, IR ir, PrunedCFG<SSAInstruction, ISSABasicBlock> cfg,
			ControlDependenceGraph<ISSABasicBlock> controlDependence, boolean own, Set<Integer> seen) {
		if (!seen.add(callee))
			return true;

		Set<Allocator> allocators = new HashSet<>();
		boolean several = false;

		// Every object the callee may be, not only a layer: the call reaches `add_weight`, so a bound method of a plain object holding a
		// layer, such as `self.heads[i].run`, selects the layer as well.
		for (InstanceKey instanceKey : this.getPointsToSet(contexts, callee)) {
			AllocationSiteInNode site = findAllocationSiteInNode(instanceKey);

			if (site == null) {
				// A constant or a Python scalar has no allocation and holds no layer. Any other object whose allocation the engine
				// doesn't place can't be told apart from the others.
				if (instanceKey instanceof ConstantKey<?> || isPythonScalarKey(instanceKey))
					continue;

				return false;
			}

			// An object the function itself allocates, such as a function it defines, is allocated afresh by each trace, whichever context
			// allocates it, so the contexts count as one allocator. Two sites of one node are two allocators (#1375).
			allocators.add(new Allocator(contexts.contains(site.getNode()) ? node : site.getNode(), site.getSite()));
			several |= this.mayBeSeveral(instanceKey);
		}

		// One layer. One allocation that may make several, as a comprehension does, needs a fixed selection, in a callee too: a
		// callee's receiver is fixed, since the call into it had its own callee value, or the receiver it passes unbound, checked so in
		// its caller.
		if (allocators.isEmpty() || allocators.size() == 1 && !several)
			return true;

		if (!(node.getDU().getDef(callee) instanceof SSAPhiInstruction phi))
			return allocators.size() == 1 && this.isReadFixedly(node, callee) || this.readsSetUpField(node, callee)
					|| own && this.readsEnclosingBinding(node, callee);

		ISSABasicBlock merge = null;

		for (ISSABasicBlock block : ir.getControlFlowGraph())
			for (Iterator<SSAPhiInstruction> phis = block.iteratePhis(); phis.hasNext();)
				if (phis.next() == phi)
					merge = block;

		if (merge == null || !cfg.containsNode(merge))
			return false;

		// The branches choosing an incoming edge: each predecessor, and its controllers, other than the merge's own.
		Set<ISSABasicBlock> choosing = new LinkedHashSet<>();

		for (Iterator<ISSABasicBlock> predNodes = cfg.getPredNodes(merge); predNodes.hasNext();) {
			ISSABasicBlock pred = predNodes.next();
			choosing.add(pred);
			choosing.addAll(getControllers(controlDependence, pred));
		}

		choosing.removeAll(getControllers(controlDependence, merge));

		for (ISSABasicBlock branch : choosing)
			if (this.varies(node, branch, ir))
				return false;

		for (int i = 0; i < phi.getNumberOfUses(); i++)
			if (!this.isSelectedFixedly(node, contexts, phi.getUse(i), ir, cfg, controlDependence, own, seen))
				return false;

		return true;
	}

	/**
	 * True iff {@code value} of a program node reads a field, not an element, of the node's receiver, every object the receiver may be is
	 * an instance of the method's own class ({@link #receivesOwnInstances(CGNode)}), and only {@code __init__} or {@code build} writes that
	 * field ({@link ReboundStateReadAnalysis#readsSetUpStateOnly(CGNode, SSAInstruction)}). However many layers the field may hold, an
	 * instance holds one of them from its construction on, and each instance traces its own function, so each first calls it on its first
	 * trace: {@code self.embedding}, set in either arm of a branch in {@code __init__}, is. A receiver passed through the class, as in
	 * {@code Embedded.project(a, x)}, is checked where it is passed ({@link #passesReceiverUnbound(CGNode, PythonInvokeInstruction)}).
	 *
	 * @param node A program node the method's trace runs.
	 * @param value A value number of {@code node}.
	 * @return True iff the value reads a field that holds one layer per instance.
	 */
	private boolean readsSetUpField(CGNode node, int value) {
		SSAInstruction def = node.getDU().getDef(value);
		int object;

		if (def instanceof SSAGetInstruction get && !get.isStatic())
			object = get.getRef();
		else if (def instanceof AstPropertyRead read && node.getIR().getSymbolTable().isConstant(read.getMemberRef()))
			object = read.getObjectRef();
		else
			return false;

		int[] parameters = node.getIR().getSymbolTable().getParameterValueNumbers();
		return parameters.length > 1 && parameters[1] == object && this.receivesOwnInstances(node)
				&& this.getReboundState().readsSetUpStateOnly(node, def);
	}

	/**
	 * True iff {@code value} of a node of the function itself reads a variable of a function enclosing it that each call of that function
	 * binds once ({@link #isBoundOnce(Pair)}), or a field, not an element, of such a variable's object that is written only while the
	 * object is set up ({@link ReboundStateReadAnalysis#readsSetUpStateOnly(CGNode, SSAInstruction)}). Each call of the enclosing function
	 * defines the function anew, so each function object reads the one object its own call bound, as each instance of a method reads its
	 * own receiver, and first calls it on its first trace: {@code model} in a {@code step} defined in {@code sample(model, x)} is, however
	 * many models the calls of {@code sample} pass. A function the decorated one calls is no such reader: one decorated function runs it
	 * for every object its own variables are bound to.
	 *
	 * @param node A node of the function itself.
	 * @param value A value number of {@code node}.
	 * @return True iff the value is one object for each function object.
	 */
	private boolean readsEnclosingBinding(CGNode node, int value) {
		SSAInstruction def = node.getDU().getDef(value);

		if (def instanceof AstLexicalRead)
			return this.isEnclosingBinding(node, value);

		int object;

		if (def instanceof SSAGetInstruction get && !get.isStatic())
			object = get.getRef();
		else if (def instanceof AstPropertyRead read && node.getIR().getSymbolTable().isConstant(read.getMemberRef()))
			object = read.getObjectRef();
		else
			return false;

		return this.isEnclosingBinding(node, object) && this.getReboundState().readsSetUpStateOnly(node, def);
	}

	/**
	 * True iff {@code value} of {@code node} is read lexically, as a function reads a variable of a scope enclosing it, and each call of
	 * the function defining the variable binds it once ({@link #isBoundOnce(Pair)}).
	 *
	 * @param node A program node.
	 * @param value A value number of {@code node}.
	 * @return True iff the value reads such a variable.
	 */
	private boolean isEnclosingBinding(CGNode node, int value) {
		if (!(node.getDU().getDef(value) instanceof AstLexicalRead read))
			return false;

		for (Access access : read.getAccesses())
			if (access.valueNumber() == value)
				return this.isBoundOnce(access.getName());

		return false;
	}

	/**
	 * True iff each call of the function defining {@code variable} binds it once: every lexical write of it in the call graph lies in that
	 * function's own code, and that code writes it by one instruction outside any loop, which is the write of a parameter on entry or a
	 * single assignment. The front end writes a variable that a nested function reads lexically at each of its bindings, and names the
	 * scope defining it in every access. A write in another function's code would be a nested function's assignment under {@code nonlocal}.
	 * Only the program's own code is scanned: a node that is no {@code AstMethod}, such as one the engine synthesizes for a summary, is
	 * read for no write.
	 * <p>
	 * TODO: The front end drops a {@code nonlocal} declaration, so such an assignment binds a local of the nested function and is no write
	 * of the variable here or in the points-to sets (https://github.com/wala/ML/issues/1304). A function reading a variable that only such
	 * an assignment rebinds is taken as reading one object until it does.
	 *
	 * @param variable A variable, as (name, defining scope).
	 * @return True iff the variable is defined by a function, not a script, and bound once per call of it.
	 */
	private boolean isBoundOnce(Pair<String, String> variable) {
		if (this.boundOnce == null) {
			Set<Pair<String, String>> written = new HashSet<>();
			Set<Pair<String, String>> rebound = new HashSet<>();

			for (CGNode node : this.callGraph) {
				IR ir = node.getIR();

				if (ir == null || !(node.getMethod() instanceof AstMethod))
					continue;

				String type = NumpyParameterFlowAnalysis.stripTypePrefix(node.getMethod().getDeclaringClass().getName().toString());
				Set<Pair<String, String>> own = new HashSet<>();

				for (SSAInstruction instruction : Iterator2Iterable.make(ir.iterateNormalInstructions()))
					if (instruction instanceof AstLexicalWrite write)
						for (Access access : write.getAccesses()) {
							Pair<String, String> name = access.getName();

							if (name.snd == null)
								continue;

							// A second write in the defining function, one in a loop, or one from another function rebinds it.
							if (!NumpyParameterFlowAnalysis.stripTypePrefix(name.snd).equals(type) || !own.add(name)
									|| isInLoop(ir, write.iIndex()))
								rebound.add(name);
						}

				written.addAll(own);
			}

			written.removeAll(rebound);
			this.boundOnce = written;
		}

		// A script's variable may also be bound by a write that is no lexical one, as under `global`
		// (https://github.com/wala/ML/issues/1116), so only a function's is taken as bound once.
		return variable.snd != null && !variable.snd.equals(Util.scriptOf(variable.snd)) && this.boundOnce.contains(variable);
	}

	/**
	 * True iff {@code invoke} may call a program method through its class, as {@code Block.project(blk, x)} does, passing its receiver as
	 * the first argument rather than binding it, which the engine publishes per call ({@link CallTargets#parameterBoundTargets}). The
	 * method's receiver clause ({@link #isReadFixedly(CGNode, int)}) then holds only if that argument is selected fixedly in the caller. A
	 * plain function's parameter is no receiver, so a layer passed to one is checked where the function calls it.
	 *
	 * @param node The node of {@code invoke}.
	 * @param invoke A call.
	 * @return True iff one of the call's targets is a method whose receiver it passes unbound.
	 */
	private boolean passesReceiverUnbound(CGNode node, PythonInvokeInstruction invoke) {
		for (Map.Entry<CGNode, Boolean> target : CallTargets.parameterBoundTargets(this.builder, node, invoke).entrySet())
			if (!Boolean.TRUE.equals(target.getValue()) && this.getDeclaringClass(target.getKey()).isPresent())
				return true;

		return false;
	}

	/**
	 * The parameters, by value number, of each of {@code traced} that may be another object on each call of the function of {@code nodes}:
	 * a parameter of a method other than its receiver, which its caller passes, a parameter of a function that is no method that its calls
	 * may pass several objects ({@link #mayReceiveSeveral(Set, int)}), and a parameter of a traced callee to which a call in a traced node
	 * passes a value read from one ({@link #readsVarying(CGNode, int, Map)}). The engine gives a function a node per call site, so within
	 * one node such a parameter may be a single object even when the calls pass different ones. A callee's parameter that its callers pass
	 * a fixed value, as {@code apply(self.dense, x)} does, doesn't vary. A starred argument spreads a sequence whose elements the analysis
	 * doesn't follow, so in a function with a varying parameter it may pass one to any parameter.
	 * <p>
	 * A variable that a traced node binds to such a value varies in turn for a function defined in that node's function, which reads what
	 * the call defining it bound. Each read of the variable in a traced node is held with the node's varying parameters, by the value
	 * number it defines. The reads are matched to the writes by the variable's name and defining scope, over every traced node of either
	 * function, so the answer doesn't depend on how many nodes the engine gives the function reading it. A variable written only outside
	 * the trace doesn't vary: a function defined by a call that the trace doesn't run reads one binding from every trace, which
	 * {@link #readsEnclosingBinding(CGNode, int)} decides.
	 *
	 * @param nodes The function's nodes.
	 * @param traced The nodes a trace runs ({@link #getTracedNodes(Set)}).
	 * @param method True iff the function is an instance method.
	 * @return Each traced node's varying parameters and varying reads of an enclosing function's variables.
	 */
	private Map<CGNode, Set<Integer>> getVaryingParameters(Set<CGNode> nodes, Set<CGNode> traced, boolean method) {
		Map<CGNode, Set<Integer>> ret = new HashMap<>();
		Deque<CGNode> worklist = new ArrayDeque<>();

		// Whether the calls may pass a slot several objects is one answer for the function, whichever node asks.
		Map<Integer, Boolean> several = new HashMap<>();

		for (CGNode node : nodes) {
			IR ir = node.getIR();

			if (ir == null)
				continue;

			// Slot 0 is the function object itself, and slot 1 of a method its receiver.
			int[] parameters = ir.getSymbolTable().getParameterValueNumbers();

			for (int i = 1; i < parameters.length; i++)
				if (method ? i > 1 || !this.isReceiver(node, parameters[i])
						: several.computeIfAbsent(i, slot -> this.mayReceiveSeveral(nodes, slot)))
					ret.computeIfAbsent(node, k -> new HashSet<>()).add(parameters[i]);

			worklist.add(node);
		}

		// The reads of each variable in the traced nodes, created when one of them binds a variable to a varying value.
		Map<Pair<String, String>, Set<Pair<CGNode, Integer>>> reads = null;

		while (!worklist.isEmpty()) {
			CGNode node = worklist.remove();

			if (!(node.getMethod() instanceof AstMethod) || node.getIR() == null)
				continue;

			for (SSAInstruction instruction : node.getIR().getInstructions()) {
				// A function defined in this one reads what this call bound, so a variable bound to a varying value varies for it.
				if (instruction instanceof AstLexicalWrite write)
					for (Access access : write.getAccesses())
						if (readsVarying(node, access.valueNumber(), ret)) {
							if (reads == null)
								reads = getLexicalReads(traced);

							for (Pair<CGNode, Integer> read : reads.getOrDefault(access.getName(), Collections.emptySet()))
								if (ret.computeIfAbsent(read.fst, k -> new HashSet<>()).add(read.snd))
									worklist.add(read.fst);
						}

				if (!(instruction instanceof PythonInvokeInstruction invoke))
					continue;

				// A starred argument spreads a sequence whose elements the analysis doesn't follow, so in a function with any varying
				// parameter it may spread one.
				boolean starred = invoke.getStarredPositions().length > 0 && !ret.getOrDefault(node, Collections.emptySet()).isEmpty();
				boolean anyVarying = starred;

				for (int i = 1; i < invoke.getNumberOfUses(); i++)
					anyVarying |= readsVarying(node, invoke.getUse(i), ret);

				if (!anyVarying)
					continue;

				Map<CGNode, Boolean> targets = CallTargets.parameterBoundTargets(this.builder, node, invoke);

				for (Map.Entry<CGNode, Boolean> target : targets.entrySet()) {
					CGNode callee = target.getKey();

					if (traced.contains(callee) && callee.getIR() != null
							&& passVarying(node, invoke, callee, Boolean.TRUE.equals(target.getValue()), ret))
						worklist.add(callee);
				}
			}
		}

		return ret;
	}

	/**
	 * The lexical reads in {@code traced}, by which a function reads a variable of a function enclosing it: for each variable, as (name,
	 * defining scope), each node reading it with the value number the read defines.
	 *
	 * @param traced The nodes a trace runs ({@link #getTracedNodes(Set)}).
	 * @return The node and the defined value of each lexical read of each variable.
	 */
	private static Map<Pair<String, String>, Set<Pair<CGNode, Integer>>> getLexicalReads(Set<CGNode> traced) {
		Map<Pair<String, String>, Set<Pair<CGNode, Integer>>> ret = new HashMap<>();

		for (CGNode node : traced)
			if (node.getIR() != null)
				for (SSAInstruction instruction : node.getIR().getInstructions())
					if (instruction instanceof AstLexicalRead read)
						for (Access access : read.getAccesses())
							ret.computeIfAbsent(access.getName(), k -> new HashSet<>()).add(Pair.make(node, access.valueNumber()));

		return ret;
	}

	/**
	 * True iff parameter slot {@code slot} of the function of {@code nodes} may be another object on another call: over the function's
	 * nodes, one per call site, the slot may be more than one object, an object that may be several ({@link #mayBeSeveral(InstanceKey)}),
	 * as one allocated in a loop is, or one whose allocation the engine doesn't place. A function that is no method has no receiver to
	 * trace a function per instance for, so one decorated function serves every call, and a layer it is passed is first called in the first
	 * trace only when every call passes the same one: {@code step(model, x)} for one {@code model} is, and a helper that two calls pass a
	 * list of layers each isn't. The calls are those the call graph holds, so an object only a call outside the analysis passes isn't seen.
	 *
	 * @param nodes The function's nodes.
	 * @param slot A parameter slot; slot 0 is the function object.
	 * @return True iff the calls of the function may pass the slot more than one object.
	 */
	private boolean mayReceiveSeveral(Set<CGNode> nodes, int slot) {
		Set<InstanceKey> objects = new HashSet<>();

		for (CGNode node : nodes) {
			IR ir = node.getIR();

			if (ir != null && slot < ir.getSymbolTable().getParameterValueNumbers().length)
				this.getPointerAnalysis().getPointsToSet(
						this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, ir.getSymbolTable().getParameter(slot)))
						.forEach(objects::add);
		}

		return objects.size() > 1 || objects.stream().anyMatch(this::mayBeSeveral);
	}

	/**
	 * Marks the parameters of {@code callee} to which {@code invoke} passes a varying value: by position, shifted past a bound receiver, or
	 * by keyword name. A varying value that fills no one parameter by either, as a starred argument, an argument spread with {@code **}, or
	 * a keyword that only {@code **kwargs} takes, may fill any, so every parameter after a bound receiver varies.
	 *
	 * @param node The node of {@code invoke}.
	 * @param invoke A call.
	 * @param callee A program function the call passes its arguments to.
	 * @param bound True iff the call binds a receiver before its arguments.
	 * @param varying Each traced node's varying parameters, updated.
	 * @return True iff a parameter of {@code callee} newly varies.
	 */
	private static boolean passVarying(CGNode node, PythonInvokeInstruction invoke, CGNode callee, boolean bound,
			Map<CGNode, Set<Integer>> varying) {
		int[] parameters = callee.getIR().getSymbolTable().getParameterValueNumbers();
		int shift = bound ? 1 : 0;
		Set<Integer> calleeVarying = varying.computeIfAbsent(callee, k -> new HashSet<>());
		Set<Integer> placed = new HashSet<>();
		boolean unplaced = false;
		boolean ret = false;

		if (invoke.getStarredPositions().length == 0)
			for (int j = 1; j < invoke.getNumberOfPositionalParameters(); j++) {
				placed.add(invoke.getUse(j));

				if (readsVarying(node, invoke.getUse(j), varying))
					if (j + shift < parameters.length)
						ret |= calleeVarying.add(parameters[j + shift]);
					else
						unplaced = true;
			}

		for (String keyword : invoke.getKeywords()) {
			placed.add(invoke.getUse(keyword));

			if (readsVarying(node, invoke.getUse(keyword), varying)) {
				boolean matched = false;

				for (int i = 1; i < parameters.length; i++) {
					String[] names = callee.getIR().getLocalNames(0, parameters[i]);

					if (names != null && Set.of(names).contains(keyword)) {
						ret |= calleeVarying.add(parameters[i]);
						matched = true;
					}
				}

				unplaced |= !matched;
			}
		}

		for (int i = 1; i < invoke.getNumberOfUses(); i++)
			if (!placed.contains(invoke.getUse(i)) && readsVarying(node, invoke.getUse(i), varying))
				unplaced = true;

		// A starred argument spreads a sequence whose elements the analysis doesn't follow.
		if (invoke.getStarredPositions().length > 0 && !varying.getOrDefault(node, Collections.emptySet()).isEmpty())
			unplaced = true;

		if (unplaced)
			ret |= markAllVarying(callee, 1 + shift, varying);

		return ret;
	}

	/**
	 * Marks every parameter of {@code callee} from slot {@code from} on varying.
	 *
	 * @param callee A program node.
	 * @param from The first parameter slot to mark; slot 0 is the function object.
	 * @param varying Each traced node's varying parameters, updated.
	 * @return True iff a parameter newly varies.
	 */
	private static boolean markAllVarying(CGNode callee, int from, Map<CGNode, Set<Integer>> varying) {
		int[] parameters = callee.getIR().getSymbolTable().getParameterValueNumbers();
		Set<Integer> calleeVarying = varying.computeIfAbsent(callee, k -> new HashSet<>());
		boolean ret = false;

		for (int i = from; i < parameters.length; i++)
			ret |= calleeVarying.add(parameters[i]);

		return ret;
	}

	/**
	 * True iff {@code value} of {@code node} is one of its varying parameters or varying reads of an enclosing function's variable
	 * ({@link #getVaryingParameters(Set, Set, boolean)}), a field or property read from one, at any depth, a phi merging one, or the result
	 * of a call passed one, which may return it. It is asked only of a callee value of a call that may reach {@code add_weight}, which a
	 * tensor parameter can't be.
	 *
	 * @param node A traced node.
	 * @param value A value number of {@code node}.
	 * @param varying Each traced node's varying parameters and reads.
	 * @return True iff the value is read from a varying parameter.
	 */
	private static boolean readsVarying(CGNode node, int value, Map<CGNode, Set<Integer>> varying) {
		return readsVarying(node, value, varying.getOrDefault(node, Collections.emptySet()), new HashSet<>());
	}

	/**
	 * Decides {@link #readsVarying(CGNode, int, Map)}.
	 *
	 * @param node A traced node.
	 * @param value A value number of {@code node}.
	 * @param varying The node's varying parameters and reads.
	 * @param seen The values already visited, along a cycle of phis.
	 * @return True iff the value is read from a varying parameter.
	 */
	private static boolean readsVarying(CGNode node, int value, Set<Integer> varying, Set<Integer> seen) {
		if (varying.contains(value))
			return true;

		if (!seen.add(value))
			return false;

		SSAInstruction def = node.getDU().getDef(value);

		if (def instanceof SSAGetInstruction get && !get.isStatic())
			return readsVarying(node, get.getRef(), varying, seen);

		if (def instanceof AstPropertyRead read)
			return readsVarying(node, read.getObjectRef(), varying, seen);

		if (def instanceof SSAPhiInstruction phi)
			for (int i = 0; i < phi.getNumberOfUses(); i++)
				if (readsVarying(node, phi.getUse(i), varying, seen))
					return true;

		// A call's result may be anything it was passed, as `pick(blk)` returning `blk` is, or anything read from it.
		if (def instanceof PythonInvokeInstruction invoke)
			for (int i = 0; i < invoke.getNumberOfUses(); i++)
				if (readsVarying(node, invoke.getUse(i), varying, seen))
					return true;

		return false;
	}

	/**
	 * True iff {@code receiver}, a receiver a call passes unbound ({@link #passesReceiverUnbound(CGNode, PythonInvokeInstruction)}), is the
	 * same object on every trace by how it is read: a field of the caller's own receiver written only while it is set up
	 * ({@link #readsSetUpField(CGNode, int)}), as {@code self.a} is when only {@code __init__} sets it, since each instance of the caller
	 * traces its own function, or another value read by a fixed selection ({@link #isReadFixedly(CGNode, int)}). How few objects its
	 * points-to set holds doesn't make it fixed, since the set may not hold every object a call outside the analysis passes:
	 * {@code self.a if flag else self.b} merges two at a phi no fixed read selects.
	 *
	 * @param node The node of the call.
	 * @param receiver A value number of {@code node}.
	 * @return True iff the value is one object on every trace.
	 */
	private boolean isReceiverSelectedFixedly(CGNode node, int receiver) {
		// A field another method may rebind can hold another receiver on a retrace.
		SSAInstruction def = node.getDU().getDef(receiver);

		if (def instanceof SSAGetInstruction || def instanceof AstPropertyRead)
			return this.readsSetUpField(node, receiver);

		return this.isReadFixedly(node, receiver);
	}

	/**
	 * True iff the receiver of {@code node}, a method, may be at least one object and every object it may be is an instance of the method's
	 * declaring class or of a class reaching it through its bases.
	 *
	 * @param node A program node.
	 * @return True iff the method receives only instances of its own class.
	 */
	private boolean receivesOwnInstances(CGNode node) {
		Optional<TypeName> declaringClass = this.getDeclaringClass(node);
		int[] parameters = node.getIR().getSymbolTable().getParameterValueNumbers();

		if (declaringClass.isEmpty() || parameters.length < 2)
			return false;

		PointerKey receiver = this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, parameters[1]);
		boolean any = false;

		for (InstanceKey instanceKey : this.getPointerAnalysis().getPointsToSet(receiver)) {
			Optional<IClass> allocatedClass = allocatedClass(instanceKey);

			if (allocatedClass.isEmpty()
					|| !Function.getClassAndBaseNames(this.builder.getClassHierarchy(), allocatedClass.get().getReference())
							.contains(declaringClass.get()))
				return false;

			any = true;
		}

		return any;
	}

	/**
	 * True iff {@code value} of a program node reads one layer of an allocation that makes several by a fixed selection: the node's
	 * receiver, since each instance of the method traces its own function, and a callee's receiver is the callee value of a call checked so
	 * in its caller, or the first argument of a call through its class checked so
	 * ({@link #passesReceiverUnbound(CGNode, PythonInvokeInstruction)}), a field or element of a value read so, under a key that is a
	 * literal or fixed ({@link #isFixed(CGNode, int)}), or the element of a loop over a fixed iterable. {@code self.blocks[i]} for a
	 * varying {@code i} isn't, in the method or in a function it calls; {@code self.d}, {@code self.blocks[0]}, {@code block} in
	 * {@code for block in self.blocks} and {@code self.blocks[i]} in {@code for i in range(self.n)} are.
	 *
	 * @param node A program node the method's trace runs.
	 * @param value A value number of {@code node}.
	 * @return True iff the value's selection is fixed across traces.
	 */
	private boolean isReadFixedly(CGNode node, int value) {
		SymbolTable symbolTable = node.getIR().getSymbolTable();
		int[] parameters = symbolTable.getParameterValueNumbers();

		// The receiver chooses: each instance traces its own function, so each first calls its own layer on its first trace.
		if (parameters.length > 1 && parameters[1] == value && this.getDeclaringClass(node).isPresent())
			return true;

		SSAInstruction def = node.getDU().getDef(value);

		if (def instanceof SSAGetInstruction get && !get.isStatic())
			return this.isReadFixedly(node, get.getRef());

		if (def instanceof AstPropertyRead read)
			return (symbolTable.isConstant(read.getMemberRef()) || this.isFixed(node, read.getMemberRef()))
					&& this.isReadFixedly(node, read.getObjectRef());

		// A loop over a fixed iterable, `next` of `iter` of it, calls every element in the same order on every trace, so each first call is
		// on the first trace.
		if (def instanceof PythonInvokeInstruction invoke && invoke.getKeywords().isEmpty() && this.callsFixedBuiltin(node, invoke))
			return this.isFixed(node, value);

		return false;
	}

	/**
	 * True iff {@code invoke} calls one of the builtins whose result is the same on every trace when its arguments are:
	 * {@link #FIXED_BUILTIN_NAMES}, through which the front end also lowers a {@code for} loop, as {@code next} of {@code iter} of the
	 * iterable.
	 *
	 * @param node The node of {@code invoke}.
	 * @param invoke A call.
	 * @return True iff the call's only callee is one of those builtins.
	 */
	private boolean callsFixedBuiltin(CGNode node, PythonInvokeInstruction invoke) {
		return FIXED_BUILTIN_NAMES.stream().anyMatch(name -> Util.callsBuiltin(this.builder, node, invoke, name));
	}

	/**
	 * True iff the exit of {@code cfg} is reachable from {@code block} along normal edges: a block reached only through an exception, such
	 * as a handler's, may still return normally.
	 *
	 * @param cfg A control-flow graph, with its exceptional edges.
	 * @param block One of its blocks.
	 * @return True iff a path of normal edges leads from {@code block} to the exit.
	 */
	private static boolean reachesExitNormally(SSACFG cfg, ISSABasicBlock block) {
		Set<ISSABasicBlock> seen = new HashSet<>(List.of(block));
		Deque<ISSABasicBlock> worklist = new ArrayDeque<>(List.of(block));

		while (!worklist.isEmpty()) {
			ISSABasicBlock current = worklist.remove();

			if (current.equals(cfg.exit()))
				return true;

			for (ISSABasicBlock next : cfg.getNormalSuccessors(current))
				if (seen.add(next))
					worklist.add(next);
		}

		return false;
	}

	/**
	 * The objects {@code call} may call, as the points-to set of its callee value gives them, or the call itself when that set is empty.
	 *
	 * @param node The node of {@code call}.
	 * @param call A call.
	 * @return The callee objects, or the call when the engine names none.
	 */
	private Set<Object> getCallees(CGNode node, SSAAbstractInvokeInstruction call) {
		return this.getCallees(Set.of(node), call);
	}

	/**
	 * The objects {@code call} may call in any of {@code contexts}, as the points-to sets of its callee value give them, or the call itself
	 * when those sets are all empty.
	 *
	 * @param contexts Nodes of the function of {@code call} ({@link #getContexts(CGNode, Set, Map)}).
	 * @param call A call.
	 * @return The callee objects, or the call when the engine names none in any context.
	 */
	private Set<Object> getCallees(Set<CGNode> contexts, SSAAbstractInvokeInstruction call) {
		Set<Object> ret = new LinkedHashSet<>(this.getPointsToSet(contexts, call.getUse(0)));

		if (ret.isEmpty())
			ret.add(call);

		return ret;
	}

	/**
	 * The objects {@code value} may be in any of {@code contexts}, nodes of one function, which share its value numbers.
	 *
	 * @param contexts Nodes of one function.
	 * @param value A value number of the function.
	 * @return The union of the value's points-to sets over the nodes.
	 */
	private Set<InstanceKey> getPointsToSet(Set<CGNode> contexts, int value) {
		Set<InstanceKey> ret = new LinkedHashSet<>();

		for (CGNode context : contexts)
			this.getPointerAnalysis().getPointsToSet(this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(context, value))
					.forEach(ret::add);

		return ret;
	}

	/**
	 * The nodes of the function of {@code nodes} from which each node a trace runs is reached: for each of {@code nodes}, the nodes its own
	 * trace runs ({@link #getTracedNodes(Set)}).
	 *
	 * @param nodes The function's nodes.
	 * @return Each traced node, mapped to the function's nodes whose traces run it.
	 */
	private Map<CGNode, Set<CGNode>> getTraceRoots(Set<CGNode> nodes) {
		Map<CGNode, Set<CGNode>> ret = new HashMap<>();

		for (CGNode root : nodes)
			for (CGNode node : this.getTracedNodes(Set.of(root)))
				ret.computeIfAbsent(node, k -> new HashSet<>()).add(root);

		return ret;
	}

	/**
	 * The contexts of {@code node}'s function that a trace of the same function object may run: {@code node} and the nodes of its function
	 * that may share its receiver and that a trace from a node of the decorated function sharing a receiver with one reaching {@code node}
	 * runs. The engine gives a function a node per calling context and may cut, per context, the arm a guard rules out
	 * (https://github.com/wala/ML/issues/1256), so a branch on a flag that is constant at each call contributes only its taken arm in each
	 * node, while a decorated function's traces span its contexts. Whether a call may first call a layer is therefore read over these
	 * nodes, not one at a time. Receivers stay apart, both the decorated method's and those of the methods its trace reaches: each instance
	 * traces its own function, so a node whose receiver may be none of the objects another's may be runs in other traces, and so do the
	 * nodes only such a node reaches, such as those of a function each instance's method defines. A node whose receiver the engine can't
	 * show to be one of its method's own instances ({@link #isReceiver(CGNode, int)}), and every node of a function that is no method, may
	 * share any.
	 *
	 * @param node A program node a trace runs.
	 * @param nodes The decorated function's nodes.
	 * @param roots Each traced node, mapped to the function's nodes whose traces run it ({@link #getTraceRoots(Set)}).
	 * @return The nodes whose facts for {@code node}'s values a trace may meet, {@code node} among them.
	 */
	private Set<CGNode> getContexts(CGNode node, Set<CGNode> nodes, Map<CGNode, Set<CGNode>> roots) {
		// The decorated function's nodes that a trace running `node` may share a function object with.
		Set<CGNode> peers = new HashSet<>();

		for (CGNode root : roots.getOrDefault(node, Set.of()))
			for (CGNode other : nodes)
				if (this.mayShareReceiver(root, other))
					peers.add(other);

		Set<CGNode> ret = new LinkedHashSet<>(List.of(node));

		for (CGNode context : this.callGraph.getNodes(node.getMethod().getReference()))
			if (this.mayShareReceiver(node, context) && !Collections.disjoint(roots.getOrDefault(context, Set.of()), peers))
				ret.add(context);

		return ret;
	}

	/**
	 * True iff {@code node} and {@code other} may run with the same receiver: either has no receiver the engine shows
	 * ({@link #getReceivers(CGNode)}), or the objects their receivers may be overlap.
	 *
	 * @param node A node.
	 * @param other Another node.
	 * @return True iff the nodes may share a receiver.
	 */
	private boolean mayShareReceiver(CGNode node, CGNode other) {
		Set<InstanceKey> receivers = this.getReceivers(node);
		Set<InstanceKey> others = this.getReceivers(other);
		return receivers.isEmpty() || others.isEmpty() || !Collections.disjoint(receivers, others);
	}

	/**
	 * The objects the receiver of {@code node}, a method, may be, when its second parameter slot holds the method's receiver
	 * ({@link #isReceiver(CGNode, int)}), memoized.
	 *
	 * @param node A node.
	 * @return The receiver's objects, or an empty set if the node has none the engine shows.
	 */
	private Set<InstanceKey> getReceivers(CGNode node) {
		Set<InstanceKey> ret = this.receiverObjects.get(node);

		if (ret == null) {
			ret = this.computeReceivers(node);
			this.receiverObjects.put(node, ret);
		}

		return ret;
	}

	/**
	 * Computes {@link #getReceivers(CGNode)}.
	 *
	 * @param node A node.
	 * @return The receiver's objects, or an empty set if the node has none the engine shows.
	 */
	private Set<InstanceKey> computeReceivers(CGNode node) {
		IR ir = node.getIR();

		if (ir == null)
			return Set.of();

		int[] parameters = ir.getSymbolTable().getParameterValueNumbers();

		if (parameters.length < 2 || !this.isReceiver(node, parameters[1]))
			return Set.of();

		return this.getPointsToSet(Set.of(node), parameters[1]);
	}

	/**
	 * The blocks reached from {@code start} without passing through {@code avoided}, forward along successors or backward along
	 * predecessors. A block of {@code avoided} is not reached.
	 *
	 * @param cfg A control-flow graph.
	 * @param start The block to start from.
	 * @param avoided The blocks not to pass through.
	 * @param backward True to follow predecessors, false to follow successors.
	 * @return The blocks reached.
	 */
	private static Set<ISSABasicBlock> getReachedAvoiding(PrunedCFG<SSAInstruction, ISSABasicBlock> cfg, ISSABasicBlock start,
			Set<ISSABasicBlock> avoided, boolean backward) {
		Set<ISSABasicBlock> ret = new HashSet<>();

		if (avoided.contains(start))
			return ret;

		Deque<ISSABasicBlock> worklist = new ArrayDeque<>(List.of(start));
		ret.add(start);

		while (!worklist.isEmpty()) {
			ISSABasicBlock current = worklist.remove();

			for (Iterator<ISSABasicBlock> next = backward ? cfg.getPredNodes(current) : cfg.getSuccNodes(current); next.hasNext();) {
				ISSABasicBlock block = next.next();

				if (!avoided.contains(block) && ret.add(block))
					worklist.add(block);
			}
		}

		return ret;
	}

	/**
	 * True iff a successor of {@code block} is in {@code blocks}.
	 *
	 * @param cfg A control-flow graph.
	 * @param block A block of {@code cfg}.
	 * @param blocks Some blocks.
	 * @return True iff {@code block} has a successor in {@code blocks}.
	 */
	private static boolean anySuccessorIn(PrunedCFG<SSAInstruction, ISSABasicBlock> cfg, ISSABasicBlock block, Set<ISSABasicBlock> blocks) {
		for (Iterator<ISSABasicBlock> succNodes = cfg.getSuccNodes(block); succNodes.hasNext();)
			if (blocks.contains(succNodes.next()))
				return true;

		return false;
	}

	/**
	 * The blocks {@code block} is transitively control dependent on.
	 *
	 * @param controlDependence The control dependence graph of the block's control-flow graph.
	 * @param block A block.
	 * @return The blocks deciding whether {@code block} runs, directly or through others.
	 */
	private static Set<ISSABasicBlock> getControllers(ControlDependenceGraph<ISSABasicBlock> controlDependence, ISSABasicBlock block) {
		Set<ISSABasicBlock> ret = new LinkedHashSet<>();
		Deque<ISSABasicBlock> worklist = new ArrayDeque<>(List.of(block));

		while (!worklist.isEmpty())
			for (Iterator<ISSABasicBlock> predNodes = controlDependence.getPredNodes(worklist.remove()); predNodes.hasNext();) {
				ISSABasicBlock controller = predNodes.next();

				if (ret.add(controller))
					worklist.add(controller);
			}

		return ret;
	}

	/**
	 * True iff {@code controller} ends in a branch whose condition may differ between traces. A block that ends otherwise, such as one
	 * ending in a call that may raise, decides nothing a retrace changes. The branch's literal operands, the constants of the IR it
	 * compares against, are fixed; each other operand, the condition value, is fixed when {@link #isFixed(CGNode, int)} shows it.
	 *
	 * @param node The node of {@code controller}.
	 * @param controller A block a call is control dependent on.
	 * @param ir The node's IR.
	 * @return True iff the block ends in a conditional branch or switch one of whose operands may vary.
	 */
	private boolean varies(CGNode node, ISSABasicBlock controller, IR ir) {
		int last = controller.getLastInstructionIndex();

		if (last < 0)
			return false;

		SSAInstruction instruction = ir.getInstructions()[last];

		if (!(instruction instanceof SSAConditionalBranchInstruction) && !(instruction instanceof SSASwitchInstruction))
			return false;

		for (int i = 0; i < instruction.getNumberOfUses(); i++) {
			int value = instruction.getUse(i);

			if (!ir.getSymbolTable().isConstant(value) && !this.isFixed(node, value))
				return true;
		}

		return false;
	}

	/**
	 * True iff {@code value} of {@code node} is the same on every trace of the function: the engine shows it
	 * ({@link #isFixedByEngine(CGNode, int)}), or it is built only from constants, the method's receiver, fields of fixed objects that are
	 * written only while their objects are set up, in {@code __init__} or a layer's {@code build}, operators over fixed operands, and
	 * {@code range}, {@code len}, {@code iter} or {@code next} of fixed arguments, the last two being how a loop over a fixed iterable
	 * steps, following the value back through the IR's def-use chains. A parameter other than the receiver, a field another method rebinds,
	 * any other call, a merge of values at a phi, and a value the walk can't trace may vary.
	 *
	 * @param node The node of {@code value}.
	 * @param value A value number of {@code node}.
	 * @return True iff the value is the same on every trace.
	 */
	private boolean isFixed(CGNode node, int value) {
		return this.isFixed(node, value, new HashSet<>());
	}

	/**
	 * Decides {@link #isFixed(CGNode, int)}.
	 *
	 * @param node The node of {@code value}.
	 * @param value A value number of {@code node}.
	 * @param seen The values already being decided, along a cycle of definitions, which is taken to vary.
	 * @return True iff the value is the same on every trace.
	 */
	private boolean isFixed(CGNode node, int value, Set<Integer> seen) {
		if (this.isFixedByEngine(node, value))
			return true;

		IR ir = node.getIR();

		if (ir == null || !seen.add(value))
			return false;

		SymbolTable symbolTable = ir.getSymbolTable();

		if (symbolTable.isConstant(value))
			return true;

		int[] parameters = symbolTable.getParameterValueNumbers();

		for (int i = 0; i < parameters.length; i++)
			if (parameters[i] == value)
				// Slot 1 of a method is its receiver, the same object on every trace of its own traced function.
				return i == 1 && this.isReceiver(node, value);

		SSAInstruction def = node.getDU().getDef(value);

		if (def instanceof AstPropertyRead read)
			return this.isFixed(node, read.getObjectRef(), seen)
					&& (symbolTable.isConstant(read.getMemberRef()) || this.isFixed(node, read.getMemberRef(), seen))
					&& this.getReboundState().readsSetUpStateOnly(node, read);

		if (def instanceof SSAGetInstruction get)
			return !get.isStatic() && this.isFixed(node, get.getRef(), seen) && this.getReboundState().readsSetUpStateOnly(node, get);

		if (def instanceof SSABinaryOpInstruction || def instanceof SSAUnaryOpInstruction)
			return this.usesAreFixed(node, def, seen);

		// A loop's test reads the next element of its iterable, which is the same sequence on every trace when the iterable is fixed.
		if (def instanceof EachElementGetInstruction || def instanceof EachElementHasNextInstruction)
			return this.isFixed(node, def.getUse(0), seen);

		if (def instanceof PythonInvokeInstruction invoke && invoke.getKeywords().isEmpty() && this.callsFixedBuiltin(node, invoke)) {
			for (int i = 1; i < invoke.getNumberOfPositionalParameters(); i++)
				if (!this.isFixed(node, invoke.getUse(i), seen))
					return false;

			return true;
		}

		return false;
	}

	/**
	 * True iff every operand of {@code instruction} is fixed ({@link #isFixed(CGNode, int, Set)}).
	 *
	 * @param node The node of {@code instruction}.
	 * @param instruction An instruction of {@code node}.
	 * @param seen The values already being decided.
	 * @return True iff each use of {@code instruction} is fixed.
	 */
	private boolean usesAreFixed(CGNode node, SSAInstruction instruction, Set<Integer> seen) {
		for (int i = 0; i < instruction.getNumberOfUses(); i++)
			if (!this.isFixed(node, instruction.getUse(i), seen))
				return false;

		return true;
	}

	/**
	 * True iff {@code value}, the second parameter slot of {@code node}, is the receiver of a method: the function is declared in a class,
	 * and every object the slot may be is an instance of that class or a subclass, per the engine's allocated classes and their bases.
	 *
	 * @param node A node.
	 * @param value The value number of {@code node}'s second parameter slot.
	 * @return True iff the slot holds the method's receiver.
	 */
	private boolean isReceiver(CGNode node, int value) {
		Optional<TypeName> declaringClass = this.getDeclaringClass(node);

		if (declaringClass.isEmpty())
			return false;

		OrdinalSet<InstanceKey> receivers = this.getPointerAnalysis()
				.getPointsToSet(this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, value));

		if (receivers.isEmpty())
			return false;

		for (InstanceKey receiver : receivers) {
			Optional<IClass> allocatedClass = allocatedClass(receiver);

			if (allocatedClass.isEmpty()
					|| !Function.getClassAndBaseNames(this.builder.getClassHierarchy(), allocatedClass.get().getReference())
							.contains(declaringClass.get()))
				return false;
		}

		return true;
	}

	/**
	 * The analysis of which fields are written outside their objects' set-up methods, created on first use.
	 *
	 * @return The rebound-state analysis over this call graph.
	 */
	private ReboundStateReadAnalysis getReboundState() {
		if (this.reboundState == null)
			this.reboundState = new ReboundStateReadAnalysis(this.callGraph, this.getPointerAnalysis(), this.tensorTypedKeys);

		return this.reboundState;
	}

	/**
	 * True iff the engine shows that {@code value}, a branch's condition, takes the same path on every trace: its points-to set is one
	 * constant, the same in every context of the node's function, so it is one literal or module constant whatever the call, or the engine
	 * types it as a tensor, and no Python value, in every context, whose branch AutoGraph traces both arms of, so the first trace makes the
	 * first call. Anything else may vary: a value whose points-to set is empty or holds two constants, and a mix, such as a tensor in one
	 * context or call and {@code None} or a Python {@code bool} in another, which takes a Python branch on one trace and a tensor branch on
	 * another. A context whose points-to set is empty but which the engine types as a tensor counts as a tensor with no Python value, so a
	 * Python value the engine doesn't model, merged there, is hidden; that is rare, since a Python {@code bool} mostly has a key.
	 *
	 * @param node The node of {@code value}.
	 * @param value A value number of {@code node}.
	 * @return True iff the engine shows the value fixed across traces.
	 */
	private boolean isFixedByEngine(CGNode node, int value) {
		boolean anyTensor = false;
		Set<InstanceKey> constants = new HashSet<>();

		for (CGNode context : this.callGraph.getNodes(node.getMethod().getReference())) {
			PointerKey pointerKey = this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(context, value);
			OrdinalSet<InstanceKey> pointsTo = this.getPointerAnalysis().getPointsToSet(pointerKey);
			boolean pythonValue = false;

			for (InstanceKey instanceKey : pointsTo)
				if (instanceKey instanceof ConstantKey<?> || isPythonScalarKey(instanceKey))
					pythonValue = true;

			if (this.tensorTypedKeys.containsKey(pointerKey) && !pythonValue)
				anyTensor = true;
			else if (pointsTo.size() == 1 && pointsTo.iterator().next() instanceof ConstantKey<?> constant)
				constants.add(constant);
			else
				// Empty in a context is unknown there; a tensor alongside a Python value is a mix.
				return false;
		}

		// Every context a tensor, or every context the same one constant.
		return anyTensor ? constants.isEmpty() : constants.size() == 1;
	}

	/**
	 * The class declaring {@code node}'s function, if it is a program function declared in a class: the engine names a function by its
	 * enclosing scope's type followed by its own name.
	 *
	 * @param node A node.
	 * @return The type name of the class declaring the node's function, or empty if the function isn't program code declared in a class.
	 */
	private Optional<TypeName> getDeclaringClass(CGNode node) {
		if (!(node.getMethod() instanceof AstMethod))
			return Optional.empty();

		String name = node.getMethod().getDeclaringClass().getName().toString();
		int slash = name.lastIndexOf('/');

		if (slash < 0)
			return Optional.empty();

		TypeName ret = TypeName.string2TypeName(name.substring(0, slash));
		IClass cls = this.builder.getClassHierarchy()
				.lookupClass(TypeReference.findOrCreate(node.getMethod().getDeclaringClass().getClassLoader().getReference(), ret));
		return cls instanceof IPythonClass ? Optional.of(ret) : Optional.empty();
	}

	/**
	 * True iff {@code node} is a layer's own {@code __init__} or {@code build}: a program function of that name declared in a class
	 * reaching {@code tf.keras.layers.Layer} or {@code tf.keras.Model}. Each sets the layer up once, before the layer's first call.
	 *
	 * @param node A node.
	 * @return True iff {@code node} sets a layer up.
	 */
	private boolean isLayerSetUp(CGNode node) {
		String name = getFunctionName(node);
		return (name.equals(PythonTypes.INIT_METHOD_NAME) || name.equals(PythonTypes.KERAS_BUILD_METHOD_NAME))
				&& this.getDeclaringClass(node).map(this::isLayerClass).orElse(false);
	}

	/**
	 * True iff {@code node} is a layer's own {@code build}, which Keras runs once per layer.
	 *
	 * @param node A node.
	 * @return True iff {@code node} is a layer's {@code build}.
	 */
	private boolean isLayerBuild(CGNode node) {
		return getFunctionName(node).equals(PythonTypes.KERAS_BUILD_METHOD_NAME) && this.isLayerSetUp(node);
	}

	/**
	 * The name of {@code node}'s function, the last segment of its type's name.
	 *
	 * @param node A node.
	 * @return The function's name.
	 */
	private static String getFunctionName(CGNode node) {
		return getSimpleName(node.getMethod().getDeclaringClass().getName());
	}

	/**
	 * The last segment of {@code name}.
	 *
	 * @param name A type name.
	 * @return The segment after the last slash.
	 */
	private static String getSimpleName(TypeName name) {
		String string = name.toString();
		return string.substring(string.lastIndexOf('/') + 1);
	}

	/**
	 * True iff the class {@code type} names reaches {@code tf.keras.layers.Layer} or {@code tf.keras.Model} through its bases.
	 *
	 * @param type A class.
	 * @return True iff the class is a layer or a model.
	 */
	private boolean isLayerClass(TypeReference type) {
		return !Collections.disjoint(Function.getClassAndBaseNames(this.builder.getClassHierarchy(), type), KERAS_TYPE_NAMES);
	}

	/**
	 * True iff the class {@code name} names reaches {@code tf.keras.layers.Layer} or {@code tf.keras.Model} through its bases.
	 *
	 * @param name A class's type name.
	 * @return True iff the class is a layer or a model.
	 */
	private boolean isLayerClass(TypeName name) {
		return !Collections.disjoint(Function.getClassAndBaseNames(this.builder.getClassHierarchy(), name), KERAS_TYPE_NAMES);
	}

	/**
	 * True iff {@code node} may reach {@code Layer.add_weight} ({@link #mayBuildLayers(CGNode)}), memoized.
	 *
	 * @param node A node.
	 * @return True iff a layer's variable creation may be reachable from {@code node}.
	 */
	private boolean reachesAddWeight(CGNode node) {
		return this.reachesAddWeight.computeIfAbsent(node, this::mayBuildLayers);
	}

	/**
	 * Finds two sublayers reachable from the receiver of {@code nodes} that may carry the same name
	 * ({@link #findCollidingSublayerNames(Set)}) when a run reaching the method may save or load weights by name
	 * ({@link #findNameKeyedCall(Set)}). Only such a run sees the names collide: a SavedModel, a checkpoint, and weights set by position
	 * key nothing by name.
	 *
	 * @param nodes The method's nodes.
	 * @return {@link LayerBuildShape#COLLIDING_NAMES} with the name and the call keying weights by name, or empty if every name is unique
	 *         or no run reaching the method keys weights by name.
	 */
	private Optional<Verdict> findCollidingNames(Set<CGNode> nodes) {
		Optional<String> nameKeyedCall = this.findNameKeyedCall(nodes);

		if (nameKeyedCall.isEmpty())
			return Optional.empty();

		return this.findCollidingSublayerNames(nodes)
				.map(verdict -> new Verdict(verdict.shape(), verdict.detail() + ", and " + nameKeyedCall.get()));
	}

	/**
	 * Describes a call saving or loading weights by name ({@link #keysNames(IR, DefUse, PythonInvokeInstruction, Set)}) in a run reaching
	 * the method of {@code nodes}: a call in a node that an entry point of the call graph, such as a script or a test, reaches when it
	 * reaches one of the method's nodes. Each entry point starts its own run, so a save in another script doesn't count, but pytest runs
	 * its tests in one process ({@link #getTestRun()}). A node no entry point reaches may be in any run, so a method with such a node
	 * counts as reaching any such call, and such a call in such a node counts as reached by any method.
	 *
	 * @param nodes The method's nodes.
	 * @return A description of the call, or of why the runs reaching the method can't be told, or empty if no run reaching the method keys
	 *         weights by name.
	 */
	private Optional<String> findNameKeyedCall(Set<CGNode> nodes) {
		Map<CGNode, BitSet> entryPoints = getEntryPointsReaching(this.callGraph);
		BitSet reaching = new BitSet();

		for (CGNode node : nodes) {
			BitSet nodeEntryPoints = entryPoints.get(node);

			if (nodeEntryPoints == null)
				return Optional.of("a run reaching `" + getFunctionName(node)
						+ "` may save or load weights by name, since its runs can't be determined");

			reaching.or(nodeEntryPoints);
		}

		// pytest runs every test it collects, and the modules holding them, in one process.
		BitSet testRun = this.getTestRun();

		if (reaching.intersects(testRun))
			reaching.or(testRun);

		for (Map.Entry<CGNode, String> call : this.getNameKeyedCalls().entrySet()) {
			BitSet callEntryPoints = entryPoints.get(call.getKey());

			if (callEntryPoints == null || callEntryPoints.intersects(reaching))
				return Optional.of(call.getValue() + " may save or load weights by name in a run reaching it");
		}

		return Optional.empty();
	}

	/**
	 * The entry points of the call graph, by their index among the fake root's successors, that pytest runs in one process: every entry
	 * point that isn't a script, which, with pytest's entry points on, is a test function or the bound method calling a test method, and
	 * every script holding a test, whose module pytest imports. pytest collects every test module into one process with shared imports, so
	 * a model a module shares is one object across them. Empty when no entry point is a pytest test's. Built once per call graph.
	 *
	 * @return The indices of the entry points of pytest's run.
	 */
	private BitSet getTestRun() {
		return testRunCache.computeIfAbsent(this.callGraph, cg -> {
			Set<MethodReference> scripts = new HashSet<>();
			Set<String> testFiles = new HashSet<>();

			for (Entrypoint entrypoint : this.builder.getOptions().getEntrypoints())
				if (entrypoint instanceof PytesttEntrypoint)
					testFiles.add(getRelativeFilename(entrypoint.getMethod().getDeclaringClass().getName()));
				else
					scripts.add(entrypoint.getMethod().getReference());

			BitSet ret = new BitSet();

			if (testFiles.isEmpty())
				return ret;

			int index = 0;

			for (Iterator<CGNode> entryPoints = cg.getSuccNodes(cg.getFakeRootNode()); entryPoints.hasNext(); index++) {
				IMethod method = entryPoints.next().getMethod();

				if (!scripts.contains(method.getReference()) || !Util.isUserCodeClass(method.getDeclaringClass())
						|| testFiles.contains(getRelativeFilename(method.getDeclaringClass().getName())))
					ret.set(index);
			}

			return ret;
		});
	}

	/**
	 * The calls in the program that save or load weights by name ({@link #keysNames(IR, DefUse, PythonInvokeInstruction, Set)}): the
	 * program nodes of the call graph holding one, each with a description of its first. Program code is what the engine says it is
	 * ({@link CallTargets#isProgramCode(CGNode)}): a library's summary is the engine's model, and its saves aren't the program's. Built
	 * once per call graph.
	 *
	 * @return The calls keying weights by name, by the program node holding each.
	 */
	private Map<CGNode, String> getNameKeyedCalls() {
		return nameKeyedCallsCache.computeIfAbsent(this.callGraph, cg -> {
			Map<CGNode, String> reached = new LinkedHashMap<>();

			for (CGNode node : cg) {
				if (!CallTargets.isProgramCode(node) || node.getIR() == null)
					continue;

				for (SSAInstruction instruction : Iterator2Iterable.make(node.getIR().iterateNormalInstructions()))
					if (instruction instanceof PythonInvokeInstruction invoke
							&& keysNames(node.getIR(), node.getDU(), invoke, cg.getPossibleTargets(node, invoke.getCallSite()))) {
						reached.put(node, describePosition(node.getMethod(), invoke));
						break;
					}
			}

			return reached;
		});
	}

	/**
	 * True iff {@code invoke} may save or load weights by name: its callee's name ({@link #getCalleeName(IR, DefUse, int, Set)}) says so. A
	 * call of {@code init_from_checkpoint} or {@code Saver} always does. A call of {@code save}, {@code save_weights} or {@code save_model}
	 * does when its {@code save_format} is the constant {@code "h5"}, or {@code "hdf5"} or {@code "keras"}, which Keras's
	 * {@code save_weights} reads as {@code "h5"}, ignoring case, or when it isn't a constant. A call of {@code save_weights} whose
	 * {@code save_format} is the constant {@code "tf"} doesn't: Keras saves a checkpoint, or raises for a path naming an HDF5 file.
	 * Otherwise, its path decides ({@link #mayNameHdf5File(IR, DefUse, int)}), even under {@code "tf"} for {@code save} and
	 * {@code save_model}, which, measured on TensorFlow 2.9.3, save to HDF5 whenever the path's suffix names it. A call of
	 * {@code load_weights} does when it passes a {@code by_name} that isn't the constant {@code False}; otherwise, its path decides. A call
	 * of {@code load_model} or {@code ModelCheckpoint} does as its path decides. The path is the {@code filepath} keyword, or else the
	 * first argument, or the second for {@code save_model}, whose first is the model. A call unpacking {@code **} keywords may pass any
	 * format and any path, so it does.
	 *
	 * @param ir The IR of {@code invoke}.
	 * @param defUse The def-use chains of {@code ir}.
	 * @param invoke A call.
	 * @param targets The call's targets in the call graph.
	 * @return True iff the call may save or load weights keyed by their names.
	 */
	private static boolean keysNames(IR ir, DefUse defUse, PythonInvokeInstruction invoke, Set<CGNode> targets) {
		SymbolTable symbolTable = ir.getSymbolTable();
		String name = getCalleeName(ir, defUse, invoke.getUse(0), targets);

		if (name == null)
			return false;

		if (NAME_KEYED_CALL_NAMES.contains(name))
			return true;

		boolean saves = SAVE_CALL_NAMES.contains(name);
		boolean loadsWeights = name.equals(LOAD_WEIGHTS_METHOD_NAME);

		if (!saves && !loadsWeights && !PATH_FORMAT_CALL_NAMES.contains(name))
			return false;

		if (unpacksKeywords(invoke))
			return true;

		int format = invoke.getUse(SAVE_FORMAT_KEYWORD);

		if (saves && format >= 0) {
			if (!symbolTable.isConstant(format) || symbolTable.isStringConstant(format)
					&& HDF5_FORMATS.contains(symbolTable.getStringValue(format).strip().toLowerCase(Locale.ROOT)))
				return true;

			if (name.equals(SAVE_WEIGHTS_METHOD_NAME) && symbolTable.isStringConstant(format)
					&& symbolTable.getStringValue(format).equals(TF_FORMAT))
				return false;
		}

		int byName = invoke.getUse(BY_NAME_KEYWORD);

		if (loadsWeights && byName >= 0 && !(symbolTable.isConstant(byName) && Boolean.FALSE.equals(symbolTable.getConstantValue(byName))))
			return true;

		int path = invoke.getUse(FILEPATH_KEYWORD);

		if (path < 0) {
			int position = name.equals(SAVE_MODEL_FUNCTION_NAME) ? 2 : 1;

			// Keras requires a save's or a load's path, so a call passing none, and no starred argument that may supply one, saves or loads
			// no Keras file. `CheckpointManager.save(checkpoint_number=n)`, which writes an object-based checkpoint, is one.
			if (position >= invoke.getNumberOfPositionalParameters() && invoke.firstStarredPosition() < 0)
				return false;

			path = getPositionalArgument(invoke, position);
		}

		return mayNameHdf5File(ir, defUse, path);
	}

	/**
	 * The name of the function or class {@code callee}, a call's callee value, reads: the attribute's name when it is read as an attribute,
	 * as {@code model.save_weights} and {@code tf.keras.models.load_model} are, or the variable's name when it is read as one, as a
	 * function imported by name, {@code from tensorflow.keras.models import load_model}, is in a function using it. A global's name is the
	 * front end's without its {@code global} keyword or any scope before the name. A name read as a variable may be the program's own
	 * function, as a {@code load_model} a program defines is, so a call whose every target in the call graph is program code has no name
	 * here: that code's own calls are read in turn.
	 *
	 * @param ir The IR of {@code callee}.
	 * @param defUse The def-use chains of {@code ir}.
	 * @param callee A call's callee value.
	 * @param targets The call's targets in the call graph.
	 * @return The name read, or {@code null} if the callee is read otherwise or is the program's own function.
	 */
	private static String getCalleeName(IR ir, DefUse defUse, int callee, Set<CGNode> targets) {
		SymbolTable symbolTable = ir.getSymbolTable();
		SSAInstruction def = defUse.getDef(callee);

		if (def instanceof AstPropertyRead read)
			return symbolTable.isStringConstant(read.getMemberRef()) ? symbolTable.getStringValue(read.getMemberRef()) : null;

		String ret = null;

		if (def instanceof AstLexicalRead lexical) {
			for (Access access : lexical.getAccesses())
				if (access.valueNumber() == callee)
					ret = access.getName().fst;
		} else if (def instanceof AstGlobalRead global) {
			String name = global.getGlobalName();
			name = name.startsWith(GLOBAL_PREFIX) ? name.substring(GLOBAL_PREFIX.length()) : name;
			ret = name.substring(name.lastIndexOf('/') + 1);
		}

		if (ret != null && !targets.isEmpty() && targets.stream().allMatch(CallTargets::isProgramCode))
			return null;

		return ret;
	}

	/**
	 * The value {@code invoke} passes at {@code position} among its positional slots, the callee being the first, as the front end lays a
	 * call out: {@code model.save(path)} passes {@code path} at 1, since its callee, the attribute read, holds the receiver.
	 *
	 * @param invoke A call.
	 * @param position A positional slot.
	 * @return The value number at the slot, or -1 if the call passes fewer arguments or a starred argument at or before the slot, which may
	 *         shift it.
	 */
	private static int getPositionalArgument(PythonInvokeInstruction invoke, int position) {
		if (position >= invoke.getNumberOfPositionalParameters()
				|| invoke.firstStarredPosition() >= 0 && invoke.firstStarredPosition() <= position)
			return -1;

		return invoke.getUse(position);
	}

	/**
	 * True iff {@code value}, a save's or a load's path, may name an HDF5 file, which Keras keys by name. A constant string ending in
	 * {@code .h5}, {@code .hdf5} or {@code .keras}, ignoring case, does, as Keras infers the format from them, and any other constant
	 * doesn't. A call of a {@code join} attribute, as {@code os.path.join(directory, "t.h5")} is, names the file by its last argument, so
	 * it is decided by that argument. A string a {@code format} call fills from a constant template is decided by the template's text after
	 * its last replacement field, when that text holds a suffix. Any other value, such as a parameter or another computed string, may.
	 *
	 * @param ir The IR of {@code value}.
	 * @param defUse The def-use chains of {@code ir}.
	 * @param value A value number of {@code ir}, or -1 if the path can't be read.
	 * @return True iff the path may name an HDF5 file.
	 */
	private static boolean mayNameHdf5File(IR ir, DefUse defUse, int value) {
		if (value < 0)
			return true;

		SymbolTable symbolTable = ir.getSymbolTable();
		int file = value;

		if (defUse.getDef(value) instanceof PythonInvokeInstruction join && join.getNumberOfPositionalParameters() > 1
				&& defUse.getDef(join.getUse(0)) instanceof AstPropertyRead read && symbolTable.isStringConstant(read.getMemberRef())
				&& symbolTable.getStringValue(read.getMemberRef()).equals(JOIN_FUNCTION_NAME)) {
			int last = join.getNumberOfPositionalParameters() - 1;

			if (join.isPositionalSlotStarred(last))
				return true;

			file = join.getUse(last);
		}

		// A string formatted from a constant template, as `"data/{}_nodes.npy".format(mode)` is, ends in the template's text after its
		// last replacement field. That text gives the suffix when it holds one; otherwise a field may supply it.
		if (defUse.getDef(file) instanceof PythonInvokeInstruction format && defUse.getDef(format.getUse(0)) instanceof AstPropertyRead read
				&& symbolTable.isStringConstant(read.getMemberRef())
				&& symbolTable.getStringValue(read.getMemberRef()).equals(FORMAT_METHOD_NAME)
				&& symbolTable.isStringConstant(read.getObjectRef())) {
			String template = symbolTable.getStringValue(read.getObjectRef());
			String tail = template.substring(template.lastIndexOf('}') + 1);

			if (!tail.contains("."))
				return true;

			String lowerCase = tail.toLowerCase(Locale.ROOT);
			return HDF5_SUFFIXES.stream().anyMatch(lowerCase::endsWith);
		}

		if (symbolTable.isStringConstant(file)) {
			String path = symbolTable.getStringValue(file);

			// TODO: Read an f-string's value as computed from the engine once it stops lowering it to its source text
			// (https://github.com/wala/ML/issues/1231).
			if (path.startsWith("\"") || path.startsWith("'"))
				return true;

			String lowerCase = path.toLowerCase(Locale.ROOT);
			return HDF5_SUFFIXES.stream().anyMatch(lowerCase::endsWith);
		}

		return !symbolTable.isConstant(file);
	}

	/**
	 * Finds two sublayers reachable from the receiver of {@code nodes} that may carry the same name. A sublayer is told apart by the node
	 * allocating it, a constructor or a summary in its context: the engine allocates the bound methods of a program layer in the layer's
	 * constructor too, and they stand for the same layer.
	 *
	 * @param nodes The method's nodes.
	 * @return {@link LayerBuildShape#COLLIDING_NAMES} with the name, or empty if every name is unique.
	 */
	private Optional<Verdict> findCollidingSublayerNames(Set<CGNode> nodes) {
		Set<InstanceKey> receivers = new HashSet<>();

		for (CGNode node : nodes) {
			IR ir = node.getIR();

			if (ir != null && ir.getSymbolTable().getParameterValueNumbers().length > 1)
				this.getPointerAnalysis()
						.getPointsToSet(
								this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, ir.getSymbolTable().getParameter(1)))
						.forEach(receivers::add);
		}

		Sublayers sublayers = this.getSublayers(receivers);

		if (sublayers == null)
			return Optional
					.of(new Verdict(LayerBuildShape.COLLIDING_NAMES, "a sublayer's allocation, and so its name, can't be determined"));

		Map<CGNode, Names> names = new HashMap<>();

		// Keras counts the names it makes per graph, so an unnamed sublayer constructed during the trace, as one a sublayer's `build` makes
		// when the method first calls it, restarts the count and may take the name of a sibling constructed before the trace. The
		// receiver's own `build` runs before the trace. A node may run on both sides, as a helper both `__init__` and a lazily run `build`
		// call does: it runs during the trace when the method reaches it, and before it when an entry point reaches it without the method.
		Set<CGNode> traced = this.getReachable(nodes, Collections.emptySet());
		Set<CGNode> untraced = this.getReachable(Collections.singleton(this.callGraph.getFakeRootNode()), nodes);

		for (Map.Entry<CGNode, Set<InstanceKey>> sublayer : sublayers.objects().entrySet()) {
			Names sublayerNames = this.getNames(sublayer.getKey(), sublayer.getValue());

			if (sublayerNames.computed())
				return Optional.of(new Verdict(LayerBuildShape.COLLIDING_NAMES,
						"a `" + getSimpleName(allocatedClass(sublayer.getValue().iterator().next()).orElseThrow().getName())
								+ "` sublayer's name is computed"));

			names.put(sublayer.getKey(), sublayerNames);
		}

		// A sublayer's variables are named under its parent's scope, the receiver's dropped, so only siblings may collide.
		Map<CGNode, Map<String, CGNode>> constantsByParent = new HashMap<>();
		Map<CGNode, Map<String, CGNode>> templatesByParent = new HashMap<>();

		// The classes Keras may name each unnamed sublayer after, by its parent and its own class.
		Map<CGNode, Map<String, Set<String>>> unnamedByParent = new HashMap<>();

		// The names Keras may make for each parent's unnamed sublayers during the trace and before it.
		Map<CGNode, Set<String>> generatedInTrace = new HashMap<>();
		Map<CGNode, Set<String>> generatedOutside = new HashMap<>();

		for (Map.Entry<CGNode, Set<InstanceKey>> sublayer : sublayers.objects().entrySet()) {
			CGNode allocator = sublayer.getKey();
			Names sublayerNames = names.get(allocator);

			for (CGNode parent : sublayers.parents().get(allocator)) {
				if (!sublayerNames.named()) {
					IClass allocatedClass = allocatedClass(sublayer.getValue().iterator().next()).orElseThrow();
					unnamedByParent.computeIfAbsent(parent, k -> new TreeMap<>())
							.computeIfAbsent(getSimpleName(allocatedClass.getName()), k -> new TreeSet<>())
							.addAll(this.getNamingClasses(allocatedClass));
					for (String namingClass : this.getNamingClasses(allocatedClass)) {
						String generated = toSnakeCase(namingClass);

						for (CGNode caller : Iterator2Iterable.make(this.callGraph.getPredNodes(allocator))) {
							if (traced.contains(caller))
								generatedInTrace.computeIfAbsent(parent, k -> new TreeSet<>()).add(generated);

							if (untraced.contains(caller) || !traced.contains(caller))
								generatedOutside.computeIfAbsent(parent, k -> new TreeSet<>()).add(generated);
						}
					}
				}

				Map<String, CGNode> constants = constantsByParent.computeIfAbsent(parent, k -> new HashMap<>());
				Map<String, CGNode> templates = templatesByParent.computeIfAbsent(parent, k -> new HashMap<>());

				for (String name : sublayerNames.constants()) {
					CGNode other = constants.putIfAbsent(name, allocator);

					if (other != null && !other.equals(allocator))
						return Optional.of(new Verdict(LayerBuildShape.COLLIDING_NAMES, "several sublayers may be named `" + name + "`"));
				}

				for (String template : sublayerNames.templates()) {
					CGNode other = templates.putIfAbsent(template, allocator);

					if (other != null && !other.equals(allocator))
						return Optional
								.of(new Verdict(LayerBuildShape.COLLIDING_NAMES, "several sublayers may be named `" + template + "`"));
				}
			}

			// One allocator stands for several layers when one of its objects may be several, which collide unless each is named apart.
			if (sublayerNames.named() && sublayer.getValue().stream().anyMatch(this::mayBeSeveral)
					&& !this.isNamedApartPerRun(allocator, sublayers, names, new HashSet<>()))
				return Optional.of(new Verdict(LayerBuildShape.COLLIDING_NAMES, "several sublayers may be named `"
						+ (sublayerNames.constants().isEmpty() ? sublayerNames.templates() : sublayerNames.constants()).iterator().next()
						+ "`"));
		}

		// A template a loop's index fills may produce a sibling's constant name, or a name another template fills.
		for (Map.Entry<CGNode, Map<String, CGNode>> parent : templatesByParent.entrySet()) {
			List<String> templates = new ArrayList<>(parent.getValue().keySet());

			for (String template : templates)
				for (String constant : constantsByParent.getOrDefault(parent.getKey(), Collections.emptyMap()).keySet())
					if (fills(template, constant))
						return Optional
								.of(new Verdict(LayerBuildShape.COLLIDING_NAMES, "several sublayers may be named `" + constant + "`"));

			for (int i = 0; i < templates.size(); i++)
				for (int j = i + 1; j < templates.size(); j++)
					if (mayFillAlike(templates.get(i), templates.get(j)))
						return Optional.of(new Verdict(LayerBuildShape.COLLIDING_NAMES,
								"sublayers named `" + templates.get(i) + "` and `" + templates.get(j) + "` may share a name"));
		}

		// Keras names an unnamed layer after its class, `dense` or `dense_<n>`, counting only the names it makes, so a sibling's constant
		// name, or a name a sibling's template fills, may be one of them.
		for (Map.Entry<CGNode, Map<String, Set<String>>> parent : unnamedByParent.entrySet())
			for (Map.Entry<String, Set<String>> unnamed : parent.getValue().entrySet())
				for (String namingClass : unnamed.getValue()) {
					String generated = toSnakeCase(namingClass);

					for (String name : constantsByParent.getOrDefault(parent.getKey(), Collections.emptyMap()).keySet())
						if (name.equals(generated) || name.startsWith(generated + "_") && !name.substring(generated.length() + 1).isEmpty()
								&& name.substring(generated.length() + 1).chars().allMatch(Character::isDigit))
							return Optional.of(new Verdict(LayerBuildShape.COLLIDING_NAMES,
									"an unnamed `" + unnamed.getKey() + "` sublayer may be named `" + name + "`, as another is"));

					for (String template : templatesByParent.getOrDefault(parent.getKey(), Collections.emptyMap()).keySet())
						if (fills(template, generated) || mayFillAlike(template, generated + "_{}"))
							return Optional.of(new Verdict(LayerBuildShape.COLLIDING_NAMES,
									"an unnamed `" + unnamed.getKey() + "` sublayer may be named as `" + template + "` fills"));
				}

		for (Map.Entry<CGNode, Set<String>> parent : generatedInTrace.entrySet())
			for (String generated : parent.getValue())
				if (generatedOutside.getOrDefault(parent.getKey(), Collections.emptySet()).contains(generated))
					return Optional.of(new Verdict(LayerBuildShape.COLLIDING_NAMES,
							"unnamed sublayers constructed during the trace and before it may both be named `" + generated + "`"));

		return Optional.empty();
	}

	/**
	 * The nodes {@code roots} reach in the call graph without passing through {@code avoiding}, the roots included.
	 *
	 * @param roots Nodes of the call graph.
	 * @param avoiding Nodes not to pass through.
	 * @return The nodes reachable from the roots.
	 */
	private Set<CGNode> getReachable(Set<CGNode> roots, Set<CGNode> avoiding) {
		Set<CGNode> ret = new HashSet<>(roots);
		Deque<CGNode> worklist = new ArrayDeque<>(roots);

		while (!worklist.isEmpty())
			for (Iterator<CGNode> succNodes = this.callGraph.getSuccNodes(worklist.remove()); succNodes.hasNext();) {
				CGNode next = succNodes.next();

				if (!avoiding.contains(next) && ret.add(next))
					worklist.add(next);
			}

		return ret;
	}

	/**
	 * The simple names of the classes Keras may name an unnamed layer of {@code allocatedClass} after: a program class's own, since Keras
	 * names a layer after {@code type(self).__name__}, and, for a library class, its own and each superclass's below
	 * {@code tf.keras.layers.Layer}, since the engine models an alias such as {@code Convolution2D} as a subclass of the class it names,
	 * {@code Conv2D}, after which Keras names it.
	 *
	 * @param allocatedClass The class of an unnamed sublayer.
	 * @return The simple names of the classes it may be named after.
	 */
	private Set<String> getNamingClasses(IClass allocatedClass) {
		Set<String> ret = new LinkedHashSet<>(List.of(getSimpleName(allocatedClass.getName())));

		if (Util.isUserCodeClass(allocatedClass))
			return ret;

		// The bases as the engine declares them, by name, without `Layer` and what lies above it.
		IClassHierarchy classHierarchy = this.builder.getClassHierarchy();
		Set<TypeName> aboveLayer = Function.getClassAndBaseNames(classHierarchy, KERAS_LAYER_TYPE.getName());

		for (TypeName base : Function.getClassAndBaseNames(classHierarchy, allocatedClass.getReference()))
			if (!aboveLayer.contains(base))
				ret.add(getSimpleName(base));

		return ret;
	}

	/**
	 * The name Keras makes for an unnamed layer of the class {@code className}, before any {@code _<n>} it appends to tell layers apart, as
	 * its {@code to_snake_case} makes it: an underscore before each capitalized word, lower-cased, and {@code private} before a leading
	 * underscore. {@code Dense} is {@code dense}, {@code LayerNormalization} {@code layer_normalization}.
	 *
	 * @param className A layer class's simple name.
	 * @return The name Keras generates from it.
	 */
	private static String toSnakeCase(String className) {
		String intermediate = className.replaceAll("(.)([A-Z][a-z0-9]+)", "$1_$2");
		String insecure = intermediate.replaceAll("([a-z])([A-Z])", "$1_$2").toLowerCase(Locale.ROOT);
		return insecure.startsWith("_") ? "private" + insecure : insecure;
	}

	/**
	 * True iff each layer {@code allocator} allocates is named apart from the others it allocates: its one constructing call runs once per
	 * iteration of the one loop whose index fills its name ({@link #getIndexedName(CGNode, int)}), or once per run of a node that runs
	 * once, or once per run of a layer's {@code __init__} or {@code build}, which runs once per layer, every one of whose layers is a
	 * sublayer named apart in turn or carrying a unique name Keras makes. The receiver isn't such a layer: decorating the method drops its
	 * scope, so when it may be several objects, their sublayers collide.
	 *
	 * @param allocator The node allocating a sublayer.
	 * @param sublayers The receiver's sublayers.
	 * @param names The names each sublayer may carry, by its allocating node.
	 * @param seen The allocators already visited, along a cycle.
	 * @return True iff the allocator's layers are named apart.
	 */
	private boolean isNamedApartPerRun(CGNode allocator, Sublayers sublayers, Map<CGNode, Names> names, Set<CGNode> seen) {
		if (!seen.add(allocator))
			return false;

		List<CGNode> callers = new ArrayList<>();
		List<PythonInvokeInstruction> calls = new ArrayList<>();

		for (CGNode caller : Iterator2Iterable.make(this.callGraph.getPredNodes(allocator)))
			for (CallSiteReference site : Iterator2Iterable.make(this.callGraph.getPossibleSites(caller, allocator)))
				for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(site))
					if (call instanceof PythonInvokeInstruction invoke) {
						callers.add(caller);
						calls.add(invoke);
					} else
						return false;

		if (calls.size() != 1 || calls.get(0).isComprehension())
			return false;

		CGNode caller = callers.get(0);
		PythonInvokeInstruction call = calls.get(0);

		// In a loop, the name must be filled from that loop's index, and the call must lie in no other loop.
		if (isInLoop(caller.getIR(), call.iIndex())) {
			Optional<IndexedName> indexed = call.getUse(NAME_KEYWORD) < 0 ? Optional.empty()
					: this.getIndexedName(caller, call.getUse(NAME_KEYWORD));

			if (indexed.isEmpty() || !names.get(allocator).constants().isEmpty()
					|| !isInOnlyLoopOf(caller.getIR(), call, indexed.get().index()))
				return false;
		}

		if (!this.mayRunMoreThanOnce(caller))
			return true;

		// A layer's set-up runs once per layer, each of which must be a sublayer named apart, or one Keras names uniquely.
		if (!this.isLayerSetUp(caller))
			return false;

		for (InstanceKey layer : this.getPointerAnalysis().getPointsToSet(
				this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(caller, caller.getIR().getSymbolTable().getParameter(1)))) {
			AllocationSiteInNode site = findAllocationSiteInNode(layer);

			if (site == null || !sublayers.objects().containsKey(site.getNode()))
				return false;

			if (names.get(site.getNode()).named() && !this.isNamedApartPerRun(site.getNode(), sublayers, names, seen))
				return false;
		}

		return true;
	}

	/**
	 * The name {@code value} of {@code node} if a loop's index fills it: {@code template.format(i)}, a call of the {@code format} attribute
	 * of a string constant with one {@code {}} field and no other brace, with {@code i} its only argument, the {@code next} of an
	 * {@code iter} of a {@code range}, as the front end lowers {@code for i in range(n)}. Distinct values of {@code i} fill distinct names.
	 * A reassigned index, an {@code enumerate}, or an f-string, which the front end reads as the constant of its source text, isn't
	 * matched.
	 *
	 * @param node The node of {@code value}.
	 * @param value A value number of {@code node}, a {@code name} argument.
	 * @return The indexed name, or empty if the name isn't filled from a loop's index.
	 */
	private Optional<IndexedName> getIndexedName(CGNode node, int value) {
		SymbolTable symbolTable = node.getIR().getSymbolTable();

		if (!(node.getDU().getDef(value) instanceof PythonInvokeInstruction format) || !format.getKeywords().isEmpty()
				|| format.getNumberOfPositionalParameters() != 2)
			return Optional.empty();

		if (!(node.getDU().getDef(format.getUse(0)) instanceof AstPropertyRead read) || !symbolTable.isStringConstant(read.getMemberRef())
				|| !symbolTable.getStringValue(read.getMemberRef()).equals(FORMAT_METHOD_NAME)
				|| !symbolTable.isStringConstant(read.getObjectRef()))
			return Optional.empty();

		String template = symbolTable.getStringValue(read.getObjectRef());

		if (!template.replaceFirst("\\{\\}", "").chars().noneMatch(c -> c == '{' || c == '}') || !template.contains("{}"))
			return Optional.empty();

		if (!(node.getDU().getDef(format.getUse(1)) instanceof PythonInvokeInstruction next) || !this.callsBuiltinOnly(node, next, "next")
				|| !(node.getDU().getDef(next.getUse(1)) instanceof PythonInvokeInstruction iter)
				|| !this.callsBuiltinOnly(node, iter, "iter")
				|| !(node.getDU().getDef(iter.getUse(1)) instanceof PythonInvokeInstruction range)
				|| !this.callsBuiltinOnly(node, range, "range"))
			return Optional.empty();

		// The iterator must be made once, outside the loop, so each `next` advances it.
		if (isInLoop(node.getIR(), iter.iIndex()) && sameCycle(node.getIR(), iter.iIndex(), next.iIndex()))
			return Optional.empty();

		return Optional.of(new IndexedName(template, next));
	}

	/**
	 * True iff two templates, each with one {@code {}} field a loop's index fills, may fill the same name, as {@code "h{}"} with {@code 10}
	 * and {@code "h1{}"} with {@code 0} both fill {@code h10}. A fill is the string of an integer, so a shared name requires one template's
	 * text before its field to start the other's, and one's text after its field to end the other's. Templates failing either, as
	 * {@code "h{}"} and {@code "ln_{}"} do, never share a name. Then what the longer prefix has beyond the shorter begins the shorter's
	 * fill, so it must begin with a digit or {@code -}, and what the longer suffix has beyond the shorter ends the other's fill, so it must
	 * end with a digit: {@code "dense{}"} never fills what {@code "dense_{}"} does, nor {@code dense} itself.
	 *
	 * @param first A template with one {@code {}} field.
	 * @param second Another template with one {@code {}} field.
	 * @return True iff the templates may fill the same name.
	 */
	private static boolean mayFillAlike(String first, String second) {
		int firstField = first.indexOf("{}");
		int secondField = second.indexOf("{}");
		String firstPrefix = first.substring(0, firstField);
		String secondPrefix = second.substring(0, secondField);
		String firstSuffix = first.substring(firstField + 2);
		String secondSuffix = second.substring(secondField + 2);
		if (!(firstPrefix.startsWith(secondPrefix) || secondPrefix.startsWith(firstPrefix))
				|| !(firstSuffix.endsWith(secondSuffix) || secondSuffix.endsWith(firstSuffix)))
			return false;

		// The longer prefix's excess is the start of the other's fill, and the longer suffix's excess the end of it.
		String prefixExcess = firstPrefix.length() > secondPrefix.length() ? firstPrefix.substring(secondPrefix.length())
				: secondPrefix.substring(firstPrefix.length());
		String suffixExcess = firstSuffix.length() > secondSuffix.length()
				? firstSuffix.substring(0, firstSuffix.length() - secondSuffix.length())
				: secondSuffix.substring(0, secondSuffix.length() - firstSuffix.length());
		return (prefixExcess.isEmpty() || Character.isDigit(prefixExcess.charAt(0)) || prefixExcess.charAt(0) == '-')
				&& (suffixExcess.isEmpty() || Character.isDigit(suffixExcess.charAt(suffixExcess.length() - 1)));
	}

	/**
	 * True iff {@code invoke} calls the builtin {@code name} with one argument and no keywords.
	 *
	 * @param node The node of {@code invoke}.
	 * @param invoke A call.
	 * @param name The builtin's name.
	 * @return True iff the call is {@code name(x)}.
	 */
	private boolean callsBuiltinOnly(CGNode node, PythonInvokeInstruction invoke, String name) {
		return invoke.getKeywords().isEmpty() && invoke.getNumberOfPositionalParameters() == 2
				&& Util.callsBuiltin(this.builder, node, invoke, name);
	}

	/**
	 * True iff {@code name} is a name {@code template} may be filled into: the template's text around its one {@code {}} field, with an
	 * integer between, as a loop's index fills it.
	 *
	 * @param template A template with one {@code {}} field.
	 * @param name A constant name.
	 * @return True iff the name may be one the template produces.
	 */
	private static boolean fills(String template, String name) {
		int field = template.indexOf("{}");
		String prefix = template.substring(0, field);
		String suffix = template.substring(field + 2);
		return name.length() > prefix.length() + suffix.length() && name.startsWith(prefix) && name.endsWith(suffix)
				&& name.substring(prefix.length(), name.length() - suffix.length()).matches("-?[0-9]+");
	}

	/**
	 * True iff {@code call} lies in the loop of {@code index}, the {@code next} defining a loop's index, and in no other: the blocks on a
	 * cycle through the index's block hold the call's, and, without the loop's one entry, hold no cycle.
	 *
	 * @param ir An IR.
	 * @param call A call of {@code ir}.
	 * @param index The {@code next} call of {@code ir} defining a loop's index.
	 * @return True iff the call runs once per iteration of that loop alone.
	 */
	private static boolean isInOnlyLoopOf(IR ir, SSAInstruction call, SSAInstruction index) {
		SSACFG cfg = ir.getControlFlowGraph();
		Set<ISSABasicBlock> loop = getCycle(cfg, cfg.getBlockForInstruction(index.iIndex()));

		if (!loop.contains(cfg.getBlockForInstruction(call.iIndex())))
			return false;

		// The loop's entries: its blocks with a predecessor outside it.
		Set<ISSABasicBlock> entries = new HashSet<>();

		for (ISSABasicBlock block : loop)
			for (Iterator<ISSABasicBlock> preds = cfg.getPredNodes(block); preds.hasNext();)
				if (!loop.contains(preds.next()))
					entries.add(block);

		if (entries.size() != 1)
			return false;

		// Without its entry, the loop holds another loop iff a cycle remains.
		ISSABasicBlock entry = entries.iterator().next();

		for (ISSABasicBlock block : loop)
			if (!block.equals(entry)) {
				Set<ISSABasicBlock> seen = new HashSet<>();
				Deque<ISSABasicBlock> worklist = new ArrayDeque<>();
				cfg.getSuccNodes(block).forEachRemaining(worklist::add);

				while (!worklist.isEmpty()) {
					ISSABasicBlock next = worklist.remove();

					if (next.equals(block))
						return false;

					if (!next.equals(entry) && loop.contains(next) && seen.add(next))
						cfg.getSuccNodes(next).forEachRemaining(worklist::add);
				}
			}

		return true;
	}

	/**
	 * True iff the instructions at {@code first} and {@code second} of {@code ir} lie on one cycle.
	 *
	 * @param ir An IR.
	 * @param first An instruction index.
	 * @param second An instruction index.
	 * @return True iff some cycle holds both instructions' blocks.
	 */
	private static boolean sameCycle(IR ir, int first, int second) {
		SSACFG cfg = ir.getControlFlowGraph();
		return getCycle(cfg, cfg.getBlockForInstruction(first)).contains(cfg.getBlockForInstruction(second));
	}

	/**
	 * The blocks of {@code cfg} on a cycle through {@code block}: those it reaches that reach it.
	 *
	 * @param cfg A control-flow graph.
	 * @param block One of its blocks.
	 * @return The blocks of the strongly connected component holding {@code block}, empty if it lies on no cycle.
	 */
	private static Set<ISSABasicBlock> getCycle(SSACFG cfg, ISSABasicBlock block) {
		Set<ISSABasicBlock> forward = new HashSet<>();
		Deque<ISSABasicBlock> worklist = new ArrayDeque<>();
		cfg.getSuccNodes(block).forEachRemaining(worklist::add);

		while (!worklist.isEmpty()) {
			ISSABasicBlock next = worklist.remove();

			if (forward.add(next))
				cfg.getSuccNodes(next).forEachRemaining(worklist::add);
		}

		if (!forward.contains(block))
			return Collections.emptySet();

		Set<ISSABasicBlock> backward = new HashSet<>();
		cfg.getPredNodes(block).forEachRemaining(worklist::add);

		while (!worklist.isEmpty()) {
			ISSABasicBlock next = worklist.remove();

			if (backward.add(next))
				cfg.getPredNodes(next).forEachRemaining(worklist::add);
		}

		forward.retainAll(backward);
		return forward;
	}

	/**
	 * The layers and models reachable from {@code receivers} through fields, at any depth, by the node allocating them, in a stable order,
	 * with the parent of each: the nearest layer holding it, or {@code null} for the receiver. The node allocating a receiver is left out.
	 *
	 * @param receivers The objects the receiver may be.
	 * @return The sublayers, or {@code null} if the engine doesn't place a sublayer's allocation.
	 */
	private Sublayers getSublayers(Set<InstanceKey> receivers) {
		Map<InstanceKey, Set<InstanceFieldPointerKey>> fields = getFieldIndex(this.getPointerAnalysis());
		Set<CGNode> receiverAllocators = new HashSet<>();

		for (InstanceKey receiver : receivers) {
			AllocationSiteInNode site = findAllocationSiteInNode(receiver);

			if (site != null)
				receiverAllocators.add(site.getNode());
		}

		// The nearest layers holding each object reached, by their allocating nodes; null is the receiver.
		Map<InstanceKey, Set<CGNode>> holders = new HashMap<>();
		Deque<InstanceKey> worklist = new ArrayDeque<>();

		for (InstanceKey receiver : receivers) {
			holders.computeIfAbsent(receiver, k -> new HashSet<>()).add(null);
			worklist.add(receiver);
		}

		Map<CGNode, Set<InstanceKey>> objects = new TreeMap<>(Comparator.comparing(Object::toString));
		Map<CGNode, Set<CGNode>> parents = new HashMap<>();

		while (!worklist.isEmpty()) {
			InstanceKey holder = worklist.remove();

			// What a sublayer holds is under its scope; what any other object holds is under its holders'.
			Set<CGNode> scopes = holders.get(holder);
			AllocationSiteInNode holderSite = findAllocationSiteInNode(holder);

			if (holderSite != null && objects.containsKey(holderSite.getNode()))
				scopes = Collections.singleton(holderSite.getNode());

			for (InstanceFieldPointerKey field : fields.getOrDefault(holder, Collections.emptySet()))
				for (InstanceKey value : this.getPointerAnalysis().getPointsToSet(field)) {
					Optional<IClass> allocatedClass = allocatedClass(value);
					boolean isLayer = allocatedClass.isPresent() && this.isLayerClass(allocatedClass.get().getReference());

					if (isLayer) {
						AllocationSiteInNode site = findAllocationSiteInNode(value);

						// A sublayer whose allocation the engine doesn't place has names that can't be read.
						if (site == null)
							return null;

						// A layer of the receiver's own class that the receiver's allocator also builds, as a recursive layer's
						// children are, is left out with it, and so are its children's names. It's rare.
						if (!receiverAllocators.contains(site.getNode())) {
							objects.computeIfAbsent(site.getNode(), k -> new HashSet<>()).add(value);
							parents.computeIfAbsent(site.getNode(), k -> new HashSet<>()).addAll(scopes);
						}
					}

					// An object is revisited only when it gains a holder; a sublayer's own fields are under its scope whatever holds it.
					if (holders.computeIfAbsent(value, k -> new HashSet<>()).addAll(scopes))
						worklist.add(value);
				}
		}

		return new Sublayers(objects, parents);
	}

	/**
	 * The fields of each object of {@code pointerAnalysis}, built once per pointer analysis.
	 *
	 * @param pointerAnalysis A pointer analysis.
	 * @return The field keys of each object.
	 */
	static Map<InstanceKey, Set<InstanceFieldPointerKey>> getFieldIndex(PointerAnalysis<InstanceKey> pointerAnalysis) {
		return fieldIndexCache.computeIfAbsent(pointerAnalysis, pa -> {
			Map<InstanceKey, Set<InstanceFieldPointerKey>> ret = new HashMap<>();

			for (PointerKey pointerKey : pa.getPointerKeys())
				if (pointerKey instanceof InstanceFieldPointerKey field)
					ret.computeIfAbsent(field.getInstanceKey(), k -> new HashSet<>()).add(field);

			return ret;
		});
	}

	/**
	 * The names the sublayer {@code allocator} allocates may carry: the {@code name} argument of each call constructing it, and, for a
	 * program class, the {@code name} argument of each {@code __init__} call its class's {@code __init__} makes, such as
	 * {@code super().__init__(name=name)}, whose points-to set holds the constructing call's argument or the parameter's default.
	 *
	 * @param allocator The node allocating the sublayer.
	 * @param objects The sublayer's objects {@code allocator} allocates.
	 * @return The names the sublayer may carry.
	 */
	private Names getNames(CGNode allocator, Set<InstanceKey> objects) {
		Set<String> constants = new TreeSet<>();
		Set<String> templates = new TreeSet<>();
		boolean computed = false;

		// Whether every call constructing it passes its name, which an `__init__` forwarding its own `name` parameter then carries.
		boolean everyCallNames = true;

		// The calls constructing it. One unpacking keywords, as `Dense(**config)` does, may pass any name.
		for (CGNode caller : Iterator2Iterable.make(this.callGraph.getPredNodes(allocator)))
			for (CallSiteReference callSite : Iterator2Iterable.make(this.callGraph.getPossibleSites(caller, allocator)))
				for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(callSite))
					if (call instanceof PythonInvokeInstruction invoke)
						if (unpacksKeywords(invoke)) {
							computed = true;
							everyCallNames = false;
						} else if (invoke.getUse(NAME_KEYWORD) >= 0) {
							Optional<IndexedName> indexed = this.getIndexedName(caller, invoke.getUse(NAME_KEYWORD));

							if (indexed.isPresent())
								templates.add(indexed.get().template());
							else
								computed |= addNames(caller, invoke.getUse(NAME_KEYWORD), constants);
						} else
							everyCallNames = false;
					else
						everyCallNames = false;

		// The `__init__` calls of its class's `__init__`, for a program class. One unpacking keywords may pass any name, unless it
		// unpacks the `__init__`'s own `**kwargs`, as `super().__init__(**kwargs)` does: that forwards only the keywords the constructing
		// calls passed, read above, and the forwarding chain's own, read here.
		if (allocator.getMethod() instanceof PythonConstructorFunction)
			for (CGNode init : this.getInitializers(allocator, objects))
				for (SSAInstruction instruction : init.getIR().getInstructions())
					if (instruction instanceof PythonInvokeInstruction invoke && callsInit(init, invoke)) {
						if (unpacksKeywords(invoke) && !forwardsOwnKeywords(init, invoke))
							computed = true;

						// An `__init__` forwarding its own `name` parameter carries what the constructing calls pass, read above.
						if (invoke.getUse(NAME_KEYWORD) >= 0 && !(everyCallNames && forwardsOwnName(init, invoke.getUse(NAME_KEYWORD))))
							computed |= addNames(init, invoke.getUse(NAME_KEYWORD), constants);
					}

		return new Names(constants, templates, computed);
	}

	/**
	 * True iff {@code value} of {@code node} is the function's own parameter named {@code name}.
	 *
	 * @param node An {@code __init__} node.
	 * @param value A value number of {@code node}, a {@code name} argument it passes.
	 * @return True iff the value is the {@code name} parameter.
	 */
	private static boolean forwardsOwnName(CGNode node, int value) {
		IR ir = node.getIR();

		if (!ir.getSymbolTable().isParameter(value))
			return false;

		String[] localNames = ir.getLocalNames(0, value);
		return localNames != null && List.of(localNames).contains(NAME_KEYWORD);
	}

	/**
	 * The program {@code __init__} nodes the constructor {@code allocator} reaches that are invoked on one of {@code objects}: its class's,
	 * and those of the bases they call.
	 *
	 * @param allocator The constructor allocating {@code objects}.
	 * @param objects The objects.
	 * @return The {@code __init__} nodes whose receiver may be one of {@code objects}.
	 */
	private Set<CGNode> getInitializers(CGNode allocator, Set<InstanceKey> objects) {
		Set<CGNode> ret = new LinkedHashSet<>();
		Deque<CGNode> worklist = new ArrayDeque<>(List.of(allocator));
		Set<CGNode> seen = new HashSet<>(List.of(allocator));

		while (!worklist.isEmpty())
			for (Iterator<CGNode> succNodes = this.callGraph.getSuccNodes(worklist.remove()); succNodes.hasNext();) {
				CGNode next = succNodes.next();

				if (next.getMethod() instanceof AstMethod && getFunctionName(next).equals(PythonTypes.INIT_METHOD_NAME) && seen.add(next)
						&& next.getIR() != null && next.getIR().getSymbolTable().getParameterValueNumbers().length > 1
						&& objects.stream().anyMatch(this.getPointerAnalysis().getPointsToSet(this.getPointerAnalysis().getHeapModel()
								.getPointerKeyForLocal(next, next.getIR().getSymbolTable().getParameter(1)))::contains)) {
					ret.add(next);
					worklist.add(next);
				}
			}

		return ret;
	}

	/**
	 * True iff {@code invoke} unpacks a mapping into its keyword arguments, {@code **kwargs}, whose keys, a {@code name} among them, it
	 * doesn't show. The front end lowers such an argument as a keyword whose name is the string of a missing one.
	 *
	 * @param invoke A call.
	 * @return True iff the call has a {@code **} argument.
	 */
	private static boolean unpacksKeywords(PythonInvokeInstruction invoke) {
		// TODO: This reads the front end's lowering of `**`; an engine query for whether a call unpacks `**` would retire it.
		return invoke.getKeywords().contains(UNPACKED_KEYWORDS);
	}

	/**
	 * True iff the {@code **} argument of {@code invoke} is the variable-keyword parameter, {@code **kwargs}, of {@code node}'s own
	 * function, as the engine declares it ({@link StarFormalDeclaration#getKeywordsParameter()}).
	 *
	 * @param node The node of {@code invoke}.
	 * @param invoke A call unpacking keywords ({@link #unpacksKeywords(PythonInvokeInstruction)}).
	 * @return True iff the call forwards the function's own {@code **kwargs}.
	 */
	private static boolean forwardsOwnKeywords(CGNode node, PythonInvokeInstruction invoke) {
		if (!(node.getMethod() instanceof StarFormalDeclaration declaration) || declaration.getKeywordsParameter() < 0)
			return false;

		int[] parameters = node.getIR().getSymbolTable().getParameterValueNumbers();
		int index = declaration.getKeywordsParameter();
		return index < parameters.length && invoke.getUse(UNPACKED_KEYWORDS) == parameters[index];
	}

	/**
	 * True iff {@code invoke} calls an {@code __init__}: its callee is read as the field {@code __init__} of an object, as
	 * {@code super().__init__} and {@code Base.__init__} are.
	 *
	 * @param node The node of {@code invoke}.
	 * @param invoke A call.
	 * @return True iff the call's callee is an {@code __init__} attribute.
	 */
	private static boolean callsInit(CGNode node, PythonInvokeInstruction invoke) {
		SSAInstruction calleeDef = node.getDU().getDef(invoke.getUse(0));

		if (calleeDef instanceof SSAGetInstruction get)
			return get.getDeclaredField().getName().toString().equals(PythonTypes.INIT_METHOD_NAME);

		if (calleeDef instanceof AstPropertyRead read) {
			SymbolTable symbolTable = node.getIR().getSymbolTable();
			return symbolTable.isStringConstant(read.getMemberRef())
					&& symbolTable.getStringValue(read.getMemberRef()).equals(PythonTypes.INIT_METHOD_NAME);
		}

		return false;
	}

	/**
	 * Adds the constant names {@code value} of {@code node} may be to {@code constants}: each constant string of its points-to set. A
	 * {@code None} adds nothing, since Keras then generates a unique name.
	 *
	 * @param node A node.
	 * @param value A value number of {@code node}, a {@code name} argument.
	 * @param constants The constant names, added to.
	 * @return True iff the value may be a name that isn't one constant string: its points-to set is empty or holds another object.
	 */
	private boolean addNames(CGNode node, int value, Set<String> constants) {
		SymbolTable symbolTable = node.getIR().getSymbolTable();

		if (symbolTable.isStringConstant(value))
			return addName(symbolTable.getStringValue(value), constants);

		if (symbolTable.isNullConstant(value))
			return false;

		OrdinalSet<InstanceKey> pointsToSet = this.getPointerAnalysis()
				.getPointsToSet(this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, value));

		if (pointsToSet.isEmpty())
			return true;

		boolean ret = false;

		for (InstanceKey instanceKey : pointsToSet)
			if (instanceKey instanceof ConstantKey<?> constant && constant.getValue() instanceof String string)
				ret |= addName(string, constants);
			else if (!(instanceKey instanceof ConstantKey<?> constant && constant.getValue() == null))
				ret = true;

		return ret;
	}

	/**
	 * Adds {@code name}, a constant string the engine publishes, to {@code constants}, unless it is the source text of an f-string, which
	 * the front end leaves as a constant starting with the opening quote, and whose value is computed.
	 *
	 * @param name A constant string.
	 * @param constants The constant names, added to.
	 * @return True iff the name is computed.
	 */
	private static boolean addName(String name, Set<String> constants) {
		// TODO: Read an f-string's value as computed from the engine once it stops lowering it to its source text
		// (https://github.com/wala/ML/issues/1231).
		if (name.startsWith("\"") || name.startsWith("'"))
			return true;

		constants.add(name);
		return false;
	}

	/**
	 * True iff {@code object} may stand for more than one object at run time: the site allocating it lies in a loop, its node may run more
	 * than once ({@link #mayRunMoreThanOnce(CGNode)}), or its node's code doesn't hold the site, as for an element of a dataset, which the
	 * engine places in the node producing the dataset.
	 *
	 * @param object An object.
	 * @return True iff the object's allocation may run more than once.
	 */
	private boolean mayBeSeveral(InstanceKey object) {
		AllocationSiteInNode site = findAllocationSiteInNode(object);

		if (site == null)
			return true;

		CGNode allocator = site.getNode();
		IR ir = allocator.getIR();

		if (ir == null)
			return true;

		// Some of the engine's keys name a call or a read in the node instead of an allocation, for which `IR.getNew` throws, so the site
		// is looked up among the node's allocations first (https://github.com/wala/ML/issues/1289).
		for (NewSiteReference candidate : Iterator2Iterable.make(ir.iterateNewSites()))
			if (candidate.equals(site.getSite()))
				return isInLoop(ir, ir.getNew(candidate).iIndex()) || this.mayRunMoreThanOnce(allocator);

		return true;
	}

	/**
	 * True iff {@code node} may run more than once in one run of the program. An entry point the fake root calls runs once. A layer's
	 * {@code build} runs once per layer, so it may run more than once when its receiver may be several objects
	 * ({@link #mayBeSeveral(InstanceKey)}). Any other node runs more than once when a site calling it is a comprehension's call, lies in a
	 * loop, or lies in a node that may run more than once, or when two sites call it that one entry point reaches. Sites reached only from
	 * different entry points, such as two scripts, belong to different runs.
	 *
	 * @param node A node.
	 * @return True iff the node may run more than once.
	 */
	private boolean mayRunMoreThanOnce(CGNode node) {
		Boolean memo = this.runsMoreThanOnce.get(node);

		if (memo != null)
			return memo;

		// Recursion may run the node more than once.
		this.runsMoreThanOnce.put(node, true);
		boolean ret = this.computeRunsMoreThanOnce(node);
		this.runsMoreThanOnce.put(node, ret);
		return ret;
	}

	/**
	 * Decides {@link #mayRunMoreThanOnce(CGNode)}.
	 *
	 * @param node A node.
	 * @return True iff the node may run more than once.
	 */
	private boolean computeRunsMoreThanOnce(CGNode node) {
		if (this.isLayerBuild(node)) {
			IR ir = node.getIR();
			OrdinalSet<InstanceKey> layers = this.getPointerAnalysis().getPointsToSet(
					this.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, ir.getSymbolTable().getParameter(1)));
			return layers.size() != 1 || this.mayBeSeveral(layers.iterator().next());
		}

		// The entry points reaching each caller with a site calling the node, once per site.
		List<BitSet> sites = new ArrayList<>();

		for (CGNode caller : Iterator2Iterable.make(this.callGraph.getPredNodes(node))) {
			if (caller.equals(this.callGraph.getFakeRootNode()) || caller.equals(this.callGraph.getFakeWorldClinitNode()))
				continue;

			IR ir = caller.getIR();

			for (CallSiteReference site : Iterator2Iterable.make(this.callGraph.getPossibleSites(caller, node))) {
				// A site that may run more than once, in a comprehension, a loop, or a caller that may run more than once.
				if (ir == null)
					return true;

				for (SSAAbstractInvokeInstruction call : ir.getCalls(site))
					if (call instanceof PythonInvokeInstruction invoke && invoke.isComprehension() || isInLoop(ir, call.iIndex()))
						return true;

				if (this.mayRunMoreThanOnce(caller))
					return true;

				// Two sites that one entry point reaches. Sites that only different entry points, such as two scripts, reach are of
				// different runs.
				BitSet entryPoints = getEntryPointsReaching(this.callGraph).get(caller);

				for (BitSet other : sites)
					if (entryPoints == null || other == null || entryPoints.intersects(other))
						return true;

				sites.add(entryPoints);
			}
		}

		return false;
	}

	/**
	 * The entry points of {@code callGraph}, the nodes its fake root calls, that reach each node, by their index among the fake root's
	 * successors. Built once per call graph.
	 *
	 * @param callGraph A call graph.
	 * @return The indices of the entry points reaching each node.
	 */
	private static Map<CGNode, BitSet> getEntryPointsReaching(CallGraph callGraph) {
		return entryPointsCache.computeIfAbsent(callGraph, cg -> {
			Map<CGNode, BitSet> ret = new HashMap<>();
			int index = 0;

			for (Iterator<CGNode> entryPoints = cg.getSuccNodes(cg.getFakeRootNode()); entryPoints.hasNext(); index++) {
				CGNode entryPoint = entryPoints.next();
				Deque<CGNode> worklist = new ArrayDeque<>(List.of(entryPoint));
				Set<CGNode> seen = new HashSet<>(List.of(entryPoint));

				while (!worklist.isEmpty()) {
					CGNode current = worklist.remove();
					ret.computeIfAbsent(current, k -> new BitSet()).set(index);

					for (Iterator<CGNode> succNodes = cg.getSuccNodes(current); succNodes.hasNext();) {
						CGNode next = succNodes.next();

						if (seen.add(next))
							worklist.add(next);
					}
				}
			}

			return ret;
		});
	}

	/**
	 * True iff the instruction at {@code index} of {@code ir} lies in a loop: its block can reach itself in the control-flow graph.
	 *
	 * @param ir An IR.
	 * @param index An instruction index of {@code ir}.
	 * @return True iff the instruction's block lies on a cycle.
	 */
	private static boolean isInLoop(IR ir, int index) {
		SSACFG cfg = ir.getControlFlowGraph();
		ISSABasicBlock block = cfg.getBlockForInstruction(index);
		Set<ISSABasicBlock> seen = new HashSet<>();
		Deque<ISSABasicBlock> worklist = new ArrayDeque<>();
		cfg.getSuccNodes(block).forEachRemaining(worklist::add);

		while (!worklist.isEmpty()) {
			ISSABasicBlock next = worklist.remove();

			if (next.equals(block))
				return true;

			if (seen.add(next))
				cfg.getSuccNodes(next).forEachRemaining(worklist::add);
		}

		return false;
	}

	/**
	 * Describes the source position of {@code instruction} of {@code node}.
	 *
	 * @param node A node.
	 * @param instruction One of its instructions.
	 * @return The function's name with the file and line, when known.
	 */
	private static String describePosition(CGNode node, SSAInstruction instruction) {
		return describePosition(node.getMethod(), instruction);
	}

	/**
	 * Describes the source position of {@code instruction} of {@code method}.
	 *
	 * @param method A method.
	 * @param instruction One of its instructions.
	 * @return The function's name with the file and line, when known.
	 */
	private static String describePosition(IMethod method, SSAInstruction instruction) {
		String ret = "`" + getSimpleName(method.getDeclaringClass().getName()) + "`";

		if (method instanceof AstMethod astMethod && astMethod.debugInfo() != null) {
			Position position = astMethod.debugInfo().getInstructionPosition(instruction.iIndex());

			if (position != null && position.getURL() != null) {
				String file = position.getURL().getPath();
				ret += " (" + file.substring(file.lastIndexOf('/') + 1) + ":" + position.getFirstLine() + ")";
			}
		}

		return ret;
	}

	/**
	 * The pointer analysis.
	 *
	 * @return The builder's pointer analysis.
	 */
	private PointerAnalysis<InstanceKey> getPointerAnalysis() {
		return this.builder.getPointerAnalysis();
	}

}
