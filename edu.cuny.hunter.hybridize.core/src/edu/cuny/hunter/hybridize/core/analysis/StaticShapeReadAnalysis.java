package edu.cuny.hunter.hybridize.core.analysis;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

import com.ibm.wala.cast.ir.ssa.AstLexicalAccess.Access;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.ir.ssa.AstLexicalWrite;
import com.ibm.wala.cast.ir.ssa.EachElementGetInstruction;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.TensorFlowApis;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.ssa.PythonPropertyWrite;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.ReflectiveMemberAccess;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSAConditionalBranchInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SSAUnaryOpInstruction;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.Pair;

/**
 * The statically-read-axis analysis behind the unresolved-axis precondition
 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/811): an interprocedural, two-color taint walk collecting, for a
 * function's parameters, the axes whose extents the body (transitively) reads <em>statically</em> and consumes where a Python integer is
 * required. Under an emitted {@code input_signature}, a wildcard axis is {@code None} at trace time, so such a consumption raises (or,
 * worse, silently misbehaves through a {@code [:None]} slice); a <em>dynamic</em> read ({@code tf.shape(x)[i]}) returns a tensor and is
 * safe, which is the distinction this walk draws.
 * <p>
 * The walk mirrors {@link NumpyParameterFlowAnalysis}'s structure with three deliberate inversions. First, a {@code .shape} property read
 * is not laundered but is the event of interest: it colors the read value as shape metadata carrying an {@link AxisRead} descriptor
 * (parameter provenance plus covered axes, narrowed by constant subscripts and slices). Second, {@code tf.shape}/{@code size}/{@code rank}
 * results <em>are</em> laundered: they are tensors, valid under a wildcard. Third, descriptors join by union rather than poisoning: where
 * provenance or coverage is lost, the descriptor widens to "any parameter"/"any axis", so the consumer errs toward declining, the
 * conservative default this precondition requires (where the walk cannot establish the property, it must decline).
 * <p>
 * Sinks are the enumerated consumption sites observed in the corpus (extensible by adding a constant and a membership entry; a new sink is
 * not a new {@link PreconditionFailure}): a weight shape passed to {@code add_weight} in a layer's {@code build}, a
 * {@code tf.reshape}/{@code tf.range} target, {@code tf.image.resize}'s {@code size}, any NumPy call's argument (issues 882 and 1062),
 * integer arithmetic over a dimension, a slice bound (where a wildcard's {@code None} silently means "to the end" rather than raising), and
 * a subscript key (where NumPy and TensorFlow silently take {@code None} as a new axis). Element-through-container flow into a reshape
 * target list is followed by coloring the written container ({@link PythonPropertyWrite}). Iterating the shape vector itself is a rank-only
 * surface like {@code len} (issue 882): it raises on an unknown rank and tolerates a known one.
 * <p>
 * Keras lazy-{@code build} reachability: a layer's {@code build} runs in {@code __call__}, before {@code call} and outside its signature,
 * on the shape of the input the layer's caller passes. A wildcard in {@code call}'s own signature therefore never reaches the layer's own
 * {@code build}, which is a call-graph <em>sibling</em> of {@code call} and is not scanned for it
 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/811). A function that applies a layer is traced with the input it
 * passes, so the applied layer's {@code build}, forward-reachable through the {@code __call__} trampoline, is that function's, seeded with
 * unknown provenance and mirroring {@code Function.subtractBuildProtocolContributions}'s reachability model. A {@code build} that
 * {@code call} invokes itself is forward-reachable too, runs inside {@code call}'s trace, and is scanned for it the same way.
 */
class StaticShapeReadAnalysis {

	/** The call graph, used to follow user-defined callees and to find reachable {@code build} methods. */
	private final CallGraph callGraph;

	/** The pointer analysis, used to resolve attribute names, module roots, and interprocedural integer constants. */
	private final PointerAnalysis<InstanceKey> pointerAnalysis;

	/** The call-graph builder, through which the engine names the TensorFlow APIs a call invokes ({@link TensorFlowApis}). */
	private final PythonSSAPropagationCallGraphBuilder builder;

	/** The scan memo, shared across the checked function's call-graph nodes. */
	private final Map<String, ScanResult> memo = new HashMap<>();

	StaticShapeReadAnalysis(CallGraph callGraph, PythonSSAPropagationCallGraphBuilder builder) {
		this.callGraph = callGraph;
		this.pointerAnalysis = builder.getPointerAnalysis();
		this.builder = builder;
	}

	/** The {@code shape} attribute, whose read is a static shape access. */
	private static final String SHAPE_MEMBER_NAME = "shape";

	/**
	 * The {@code get_shape} method, which returns the same {@code TensorShape} as {@code .shape}: reading it is a static shape access too
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1338).
	 */
	private static final String GET_SHAPE_MEMBER_NAME = "get_shape";

	/** The {@code dtype} attribute: a trace-time constant, laundering taint. */
	private static final String DTYPE_MEMBER_NAME = "dtype";

	/** The {@code add_weight} member: a shape-consuming sink when a statically-read dimension flows into it (a weight extent). */
	private static final String ADD_WEIGHT_MEMBER_NAME = "add_weight";

	/** Keras's static shape accessor: {@code K.int_shape(x)} is a static read, like {@code x.shape}. */
	private static final String INT_SHAPE_MEMBER_NAME = "int_shape";

	/**
	 * Keras's rank accessor: {@code K.ndim(x)} reads {@code x}'s rank, like {@code x.shape.rank}, so it is {@code None} under an
	 * unknown-rank signature and a trace-time integer under a known one: a rank-only read whose result launders
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1335).
	 */
	private static final String NDIM_MEMBER_NAME = "ndim";

	/** The built-in {@code slice} constructor, into which a Python {@code x[a:b:c]} subscript is lowered. */
	private static final String SLICE_BUILTIN_NAME = "slice";

	/** The trailing declaring-class segment naming a Keras lazy-{@code build} method. */
	private static final String BUILD_METHOD_NAME_SUFFIX = "/build";

	/**
	 * Type-name prefixes of the summarized Keras endpoints a built-in layer application dispatches to (the summary class and its method
	 * trampoline). A target under either marks the callee as a built-in layer, whose {@code build} reads a static axis off the input shape
	 * (issue 883); the {@code /class/} namespace segment is excluded below, since it holds constructors, and passing a parameter-derived
	 * value to a layer constructor is not an input-shape flow.
	 */
	private static final Set<String> KERAS_ENDPOINT_TYPE_NAME_PREFIXES = Set.of("Ltensorflow/keras/", "L$tensorflow/keras/");

	/** The namespace segment holding class objects (constructors), excluded from the built-in-layer predicate. */
	private static final String CLASS_NAMESPACE_SEGMENT = "/class/";

	/**
	 * True iff {@code invoke} resolves to a summarized Keras endpoint: a call-graph target declared under the Keras namespace (or its
	 * {@code $}-prefixed trampoline), excluding {@code /class/} constructor nodes.
	 *
	 * @param node The node containing {@code invoke}.
	 * @param invoke The invoke instruction to test.
	 * @return True iff {@code invoke} applies a built-in Keras layer.
	 */
	private boolean invokesBuiltInKerasLayer(CGNode node, PythonInvokeInstruction invoke) {
		for (CGNode target : this.callGraph.getPossibleTargets(node, invoke.getCallSite())) {
			String name = target.getMethod().getReference().getDeclaringClass().getName().toString();

			if (KERAS_ENDPOINT_TYPE_NAME_PREFIXES.stream().anyMatch(name::startsWith) && !name.contains(CLASS_NAMESPACE_SEGMENT))
				return true;
		}

		return false;
	}

	/**
	 * Fully-qualified names of the TensorFlow dynamic shape ops, whose results are tensors and therefore valid under a wildcard axis: their
	 * reads are laundered, the central static/dynamic distinction of the precondition.
	 */
	static final Set<String> DYNAMIC_SHAPE_OP_FQNS = Set.of("tensorflow.shape", "tensorflow.size", "tensorflow.rank");

	/**
	 * Fully-qualified names of the ops whose arguments require Python integers for a shape target: a statically-read dimension flowing into
	 * them is a sink ({@code tf.reshape}'s target list; {@code tf.range}'s bounds, the {@code _qe_masking} consumption;
	 * {@code tf.image.resize}'s {@code size}, the {@code _upsample_add} consumption of issue 882).
	 */
	static final Set<String> SHAPE_TARGET_OP_FQNS = Set.of("tensorflow.reshape", "tensorflow.range", "tensorflow.image.resize");

	/**
	 * The arguments of an op that a statically-read dimension breaks: positional indices, from 0 for the first argument after the callee,
	 * and keyword names.
	 *
	 * @param positions The positional indices.
	 * @param keywords The keyword names.
	 */
	record ShapeArguments(Set<Integer> positions, Set<String> keywords) {
	}

	/**
	 * The TensorFlow ops that take a shape, a count or a fill value, keyed by fully-qualified name, with every argument a dimension can
	 * fill except {@code dtype} and {@code name} (TensorFlow 2.9.3). A {@code None} dimension in one of them either raises at trace time
	 * (issue 1058) or is accepted and changes what the op computes
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1066): {@code tf.random.uniform}'s float {@code maxval} means
	 * 1, {@code tf.eye}'s {@code num_columns} means square, {@code tf.one_hot}'s {@code on_value} and {@code off_value} fall back to 1 and
	 * 0 and its {@code axis} to -1, a random op's {@code seed} leaves it unseeded, and {@code tf.sequence_mask}'s {@code maxlen} means the
	 * longest length. A changed meaning makes the signature as unwritable as a raise. {@code tf.split}'s {@code num} is unused beside an
	 * integer {@code num_or_size_splits} but is counted too, as the simpler rule.
	 */
	static final Map<String, ShapeArguments> SHAPE_ARGUMENT_OPS = Map.ofEntries(
			Map.entry("tensorflow.ones", new ShapeArguments(Set.of(0), Set.of("shape"))),
			Map.entry("tensorflow.zeros", new ShapeArguments(Set.of(0), Set.of("shape"))),
			Map.entry("tensorflow.fill", new ShapeArguments(Set.of(0, 1), Set.of("dims", "value"))),
			Map.entry("tensorflow.eye", new ShapeArguments(Set.of(0, 1, 2), Set.of("num_rows", "num_columns", "batch_shape"))),
			Map.entry("tensorflow.random.normal", new ShapeArguments(Set.of(0, 1, 2, 4), Set.of("shape", "mean", "stddev", "seed"))),
			Map.entry("tensorflow.random.truncated_normal",
					new ShapeArguments(Set.of(0, 1, 2, 4), Set.of("shape", "mean", "stddev", "seed"))),
			Map.entry("tensorflow.random.uniform", new ShapeArguments(Set.of(0, 1, 2, 4), Set.of("shape", "minval", "maxval", "seed"))),
			Map.entry("tensorflow.broadcast_to", new ShapeArguments(Set.of(0, 1), Set.of("input", "shape"))),
			Map.entry("tensorflow.tile", new ShapeArguments(Set.of(0, 1), Set.of("input", "multiples"))),
			Map.entry("tensorflow.one_hot",
					new ShapeArguments(Set.of(0, 1, 2, 3, 4), Set.of("indices", "depth", "on_value", "off_value", "axis"))),
			Map.entry("tensorflow.split", new ShapeArguments(Set.of(0, 1, 2, 3), Set.of("value", "num_or_size_splits", "axis", "num"))),
			Map.entry("tensorflow.sequence_mask", new ShapeArguments(Set.of(0, 1), Set.of("lengths", "maxlen"))));

	/**
	 * The TensorFlow ops that require the static rank of a tensor argument, keyed by fully-qualified name as the engine names them
	 * ({@link TensorFlowApis}), with that argument's position and keyword. Each raises at trace time on an unknown-rank argument and
	 * accepts a known rank with wildcard axes (TensorFlow 2.9.3): {@code tf.image.resize} raises {@code 'images' contains no shape}, and
	 * {@code tf.image.central_crop} that {@code image} should have rank 3 or 4. A parameter-derived value reaching one is a rank-only
	 * requirement, like a built-in Keras layer's input (issue 883), so it withholds an unknown-rank signature and leaves a known-rank one
	 * writable (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1150).
	 */
	private static final Map<String, ShapeArguments> RANK_REQUIRING_OPS = Map.of("tensorflow.image.resize",
			new ShapeArguments(Set.of(0), Set.of("images")), "tensorflow.image.central_crop",
			new ShapeArguments(Set.of(0), Set.of("image")));

	/**
	 * Names of the Python builtins that require an integer argument: a statically-read dimension reaching either is {@code None} under a
	 * wildcard axis, and {@code range(None)} and {@code int(None)} raise {@code TypeError} (issue 1058).
	 */
	private static final Set<String> INTEGER_BUILTIN_NAMES = Set.of("range", "int");

	/**
	 * Names of the binary operators constituting integer arithmetic over a dimension, matched by {@code toString()} since the operator
	 * enums live in non-exported WALA packages. Comparisons are not arithmetic and are handled separately, by
	 * {@link #COMPARISON_OPERATOR_NAMES}, because they break differently.
	 */
	private static final Set<String> ARITHMETIC_OPERATOR_NAMES = Set.of("add", "sub", "mul", "div", "rem", "mod", "floordiv", "pow");

	/**
	 * Names of the comparison operators, matched like {@link #ARITHMETIC_OPERATOR_NAMES}.
	 * <p>
	 * These were once excluded outright, on the reasoning that {@code x.shape[1] == 4} is {@code False} under a wildcard rather than a
	 * raise. That is true of the comparison and false of the program. The comparison does not raise; its RESULT changes, and a changed
	 * result that decides a branch can raise whatever the branch guards. A Keras attention layer in the wild does exactly that:
	 *
	 * <pre>
	 * if self.hidden_size != encoder_output.shape[-1]:
	 *     raise ValueError("Dim of {} and {} must equal".format(...))
	 * </pre>
	 *
	 * Under a wildcard the read is {@code None}, {@code 100 != None} is {@code True}, and the guard raises on every call, while the same
	 * function runs correctly with a bare decorator, where per-shape tracing makes the read concrete.
	 * <p>
	 * The general point the old rationale missed is that "requires a Python integer" and "is broken by {@code None}" are different
	 * predicates, and the second is the one this precondition needs. Arithmetic, reshape targets and buffer shapes satisfy both; a
	 * comparison satisfies only the second, accepting {@code None} and yielding the wrong answer, which is the quieter failure.
	 * <p>
	 * The sink is a dimension operand of a comparison BRANCH, not a comparison instruction: `if a != b` lowers to a conditional branch
	 * carrying the operator, so no comparison instruction is produced. A comparison whose value is merely returned or stored does produce
	 * one, and it decides no branch, so it stays unflagged; flagging it would decline functions that are fine.
	 */
	static final Set<String> COMPARISON_OPERATOR_NAMES = Set.of("eq", "ne", "lt", "le", "gt", "ge");

	/**
	 * Member names on a shape vector whose read is rank-sensitive but extent-insensitive: {@code as_list} raises on an unknown-rank shape,
	 * and {@code rank}/{@code ndims} yield {@code None} instead of an integer, breaking any downstream use (#809). All three tolerate a
	 * known-rank shape with dynamic axes, so their reads are recorded separately from axis reads and resolved by rank alone. The
	 * {@code rank}/{@code ndims} results are trace-time integer constants under a known rank, so the read launders; {@code as_list}'s
	 * result is the dimension list itself and keeps the shape taint for per-axis consumption.
	 */
	private static final Set<String> RANK_SENSITIVE_MEMBER_NAMES = Set.of("as_list", "rank", "ndims");

	/** The {@code as_list} member, whose call result keeps the receiver's shape taint (unlike {@code rank}/{@code ndims}). */
	private static final String AS_LIST_MEMBER_NAME = "as_list";

	/** The members whose shape-tainted bound method, when called, returns a value carrying the same descriptor. */
	private static final Set<String> FORWARDING_MEMBER_NAMES = Set.of(AS_LIST_MEMBER_NAME, GET_SHAPE_MEMBER_NAME);

	/** The built-in {@code len}, whose application to a shape vector raises on unknown rank (#809). */
	private static final String LEN_BUILTIN_NAME = "len";

	/**
	 * A statically-read axis requirement: the parameters whose axes are read ({@code parameterOrdinals}, 0-based among the checked
	 * function's non-receiver parameters; {@code null} means provenance was lost and <em>any</em> tensor parameter may be the source) and
	 * the covered axes ({@code axes}; {@code null} means coverage was lost and <em>any</em> axis may be read). A negative axis counts from
	 * the end, resolved against the inferred spec's own rank by the consumer.
	 */
	record AxisRead(Set<Integer> parameterOrdinals, Set<Integer> axes) {

		/**
		 * The union join of two axis reads. A {@code null} <em>argument</em> is the identity (no prior read to merge with); a {@code null}
		 * <em>field</em> (unknown provenance or coverage) absorbs, so the union of anything with unknown is unknown.
		 */
		static AxisRead join(AxisRead a, AxisRead b) {
			if (a == null)
				return b;
			if (b == null)
				return a;

			Set<Integer> parameters = a.parameterOrdinals() == null || b.parameterOrdinals() == null ? null
					: union(a.parameterOrdinals(), b.parameterOrdinals());
			Set<Integer> axes = a.axes() == null || b.axes() == null ? null : union(a.axes(), b.axes());

			return new AxisRead(parameters, axes);
		}

		private static Set<Integer> union(Set<Integer> a, Set<Integer> b) {
			Set<Integer> ret = new TreeSet<>(a);
			ret.addAll(b);
			return ret;
		}
	}

	/**
	 * The two read populations a scan collects: {@code axisReads} are extent-sensitive (an axis read consumed at a sink, resolved
	 * per-axis), while {@code rankReads} are rank-sensitive only ({@code as_list}, {@code rank}/{@code ndims}, {@code len}; #809;
	 * {@code K.ndim}; #1335), resolved solely by whether the affected spec has a known rank.
	 */
	record StaticShapeReads(Set<AxisRead> axisReads, Set<AxisRead> rankReads) {
	}

	/**
	 * The requirements collected from {@code node} and everything reachable during tracing: for each parameter axis read statically and
	 * consumed at a sink, one {@link AxisRead}, split into the extent-sensitive and rank-sensitive-only populations (see
	 * {@link StaticShapeReads}). Both empty means no statically-read shape surface is consumed, so any signature is safe on this account.
	 *
	 * @param node The call-graph node of the checked function.
	 * @param method True iff the function is an instance method, in which case the receiver slot is not a source.
	 * @return The requirements the emitted signature must satisfy.
	 */
	StaticShapeReads staticallyReadAxes(CGNode node, boolean method) {
		IR ir = node.getIR();

		if (ir == null)
			return new StaticShapeReads(Set.of(), Set.of());

		// Parameter value numbers: slot 0 is the function object itself; slot 1 is the receiver for an instance method. The ordinal is
		// the 0-based position among the remaining (non-receiver) parameters, matching the inferred signature's parameter order.
		int[] parameters = ir.getSymbolTable().getParameterValueNumbers();
		Map<Integer, Set<Integer>> valueSeed = new HashMap<>();

		for (int i = method ? 2 : 1; i < parameters.length; i++)
			valueSeed.put(parameters[i], Set.of(i - (method ? 2 : 1)));

		Set<AxisRead> reads = new HashSet<>();
		Set<AxisRead> rankReads = new HashSet<>();

		if (!valueSeed.isEmpty()) {
			ScanResult result = this.scan(node, valueSeed, Map.of(), Map.of(), Map.of());
			reads.addAll(result.reads());
			rankReads.addAll(result.rankReads());
		}

		// The `build` that `__call__` runs is not scanned for the layer's own `call`: it runs before `call`, outside `call`'s signature,
		// on the caller's input (issue 811). A sublayer's `build` is forward-reachable through the trampoline, but the Keras library
		// frames between `call` and `build` are summarized, so taint cannot flow through them slot-by-slot: seed every reachable
		// `build`'s `input_shape` with unknown provenance instead, including a `build` that `call` invokes itself. Where the input
		// derives from no parameter, this over-approximates and may over-block; accepted safety-first, mirroring the numpy
		// precondition's stance.
		this.scanReachableBuilds(node, reads, rankReads);

		return new StaticShapeReads(reads, rankReads);
	}

	/** Scans every {@code build} method forward-reachable from {@code node} (a sublayer's, via the trampoline), unknown provenance. */
	private void scanReachableBuilds(CGNode node, Set<AxisRead> reads, Set<AxisRead> rankReads) {
		Set<CGNode> seen = new HashSet<>();
		Deque<CGNode> worklist = new ArrayDeque<>();

		seen.add(node);
		worklist.add(node);

		while (!worklist.isEmpty()) {
			CGNode current = worklist.remove();

			if (current != node
					&& current.getMethod().getReference().getDeclaringClass().getName().toString().endsWith(BUILD_METHOD_NAME_SUFFIX))
				this.scanBuild(current, reads, rankReads);

			for (Iterator<CGNode> successors = this.callGraph.getSuccNodes(current); successors.hasNext();) {
				CGNode next = successors.next();

				if (seen.add(next))
					worklist.add(next);
			}
		}
	}

	/**
	 * Scans a {@code build} method with its {@code input_shape} parameter seeded as shape metadata of unknown provenance, covering all axes
	 * until narrowed by subscripts inside {@code build}, accumulating both read populations into {@code reads} and {@code rankReads}.
	 */
	private void scanBuild(CGNode buildNode, Set<AxisRead> reads, Set<AxisRead> rankReads) {
		IR ir = buildNode.getIR();

		if (ir == null)
			return;

		int[] parameters = ir.getSymbolTable().getParameterValueNumbers();

		// build(self, input_shape): slot 0 is the function object, slot 1 the receiver, slot 2 the shape.
		if (parameters.length <= 2)
			return;

		ScanResult result = this.scan(buildNode, Map.of(), Map.of(parameters[2], new AxisRead(null, null)), Map.of(), Map.of());
		reads.addAll(result.reads());
		rankReads.addAll(result.rankReads());
	}

	/**
	 * The result of a scan: the {@link AxisRead}s whose descriptors reached an extent-sensitive sink, the rank-sensitive-only reads
	 * ({@code as_list}/{@code rank}/{@code ndims}/{@code len}; #809), whether any value taint escaped (reached a non-shape, non-laundering
	 * use), and the descriptor this node's returns carry back to the caller ({@code null} when no shape-tainted value is returned).
	 */
	private record ScanResult(Set<AxisRead> reads, Set<AxisRead> rankReads, boolean valueEscapes, AxisRead returnDescriptor,
			Set<Integer> returnProvenance) {
	}

	/**
	 * Worklist taint propagation over {@code node}'s def-use chains. A <em>value</em> taint marks a tensor value derived from the checked
	 * function's parameters, carrying the set of source-parameter ordinals; a <em>shape</em> taint marks a value derived from a static
	 * shape read, carrying an {@link AxisRead} descriptor. Static reads create shape taint; dynamic reads ({@code tf.shape} etc.) and
	 * {@code dtype} reads launder; constant subscripts and slices narrow a descriptor's covered axes; container writes propagate shape
	 * taint onto the written container (a reshape target list); sinks record the consumed descriptor. Memoized per (node, seeds) with an
	 * optimistic cycle guard, following {@link NumpyParameterFlowAnalysis}.
	 * <p>
	 * Taint crosses into nested functions through their closures as it does in {@link NumpyParameterFlowAnalysis}
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1061): a tainted value written lexically taints the variable,
	 * identified by its name and defining scope, its lexical reads inherit the taint, and every function nested in its defining scope that
	 * this node calls is also scanned with the lexical taint, its returned taint coloring the call's result.
	 *
	 * @param node The node to scan.
	 * @param valueSeed The value-tainted value numbers, each with its source-parameter ordinals.
	 * @param shapeSeed The shape-tainted value numbers, each with its {@link AxisRead} descriptor.
	 * @param lexicalValueSeed The value-tainted lexical variables, as (name, defining scope), each with its source-parameter ordinals.
	 * @param lexicalShapeSeed The shape-tainted lexical variables, each with its {@link AxisRead} descriptor.
	 * @return The scan's result.
	 */
	private ScanResult scan(CGNode node, Map<Integer, Set<Integer>> valueSeed, Map<Integer, AxisRead> shapeSeed,
			Map<Pair<String, String>, Set<Integer>> lexicalValueSeed, Map<Pair<String, String>, AxisRead> lexicalShapeSeed) {
		String key = this.renderMemoKey(node, valueSeed, shapeSeed, lexicalValueSeed, lexicalShapeSeed);
		ScanResult cached = this.memo.get(key);

		if (cached != null)
			return cached;

		// Optimistic cycle guard: a recursive revisit contributes nothing new.
		this.memo.put(key, new ScanResult(Set.of(), Set.of(), false, null, null));

		IR ir = node.getIR();

		if (ir == null)
			return new ScanResult(Set.of(), Set.of(), false, null, null);

		DefUse defUse = node.getDU();
		Map<Integer, Set<Integer>> valueProvenance = new HashMap<>(valueSeed);
		Map<Integer, AxisRead> shapeDescriptors = new HashMap<>(shapeSeed);
		Deque<Integer> worklist = new ArrayDeque<>();
		worklist.addAll(valueSeed.keySet());
		worklist.addAll(shapeSeed.keySet());
		Set<AxisRead> reads = new HashSet<>();
		Set<AxisRead> rankReads = new HashSet<>();
		boolean valueEscapes = false;
		AxisRead returnDescriptor = null;
		Set<Integer> returnProvenance = null;
		// The tainted lexical variables: those inherited from the caller, and those this node writes from a tainted value (issue 1061).
		Map<Pair<String, String>, Set<Integer>> lexicalValues = new HashMap<>(lexicalValueSeed);
		Map<Pair<String, String>, AxisRead> lexicalShapes = new HashMap<>(lexicalShapeSeed);

		lexicalValues
				.forEach((name, provenance) -> colorLexicalReads(ir, name, provenance, null, valueProvenance, shapeDescriptors, worklist));
		lexicalShapes
				.forEach((name, descriptor) -> colorLexicalReads(ir, name, null, descriptor, valueProvenance, shapeDescriptors, worklist));

		while (true) {
			// A nested function reading a tainted variable through its closure need receive no tainted argument, so the walk may never
			// reach its call. Once the walk settles, scan each function this node calls that is nested in a tainted variable's defining
			// scope, with the lexical taint alone; its returned taint colors the call's result, which resumes the walk (issue 1061).
			if (worklist.isEmpty()) {
				if (!lexicalValues.isEmpty() || !lexicalShapes.isEmpty())
					for (SSAInstruction instruction : ir.getInstructions()) {
						if (!(instruction instanceof PythonInvokeInstruction invoke))
							continue;

						for (CGNode target : this.callGraph.getPossibleTargets(node, invoke.getCallSite())) {
							if (Util.isTensorFlowNode(target) || target.getIR() == null
									|| !NumpyParameterFlowAnalysis.isNestedInAny(target, lexicalValues.keySet())
											&& !NumpyParameterFlowAnalysis.isNestedInAny(target, lexicalShapes.keySet()))
								continue;

							ScanResult nested = this.scan(target, Map.of(), Map.of(),
									NumpyParameterFlowAnalysis.enclosingNames(target, lexicalValues),
									NumpyParameterFlowAnalysis.enclosingNames(target, lexicalShapes));
							reads.addAll(nested.reads());
							rankReads.addAll(nested.rankReads());

							if (nested.valueEscapes())
								valueEscapes = true;

							for (int d = 0; d < invoke.getNumberOfDefs(); d++)
								if (nested.returnProvenance() != null)
									colorValue(invoke.getDef(d), nested.returnProvenance(), valueProvenance, shapeDescriptors, worklist);
								else if (nested.returnDescriptor() != null)
									colorShape(invoke.getDef(d), nested.returnDescriptor(), valueProvenance, shapeDescriptors, worklist);
						}
					}

				// A nested function this node does not call itself, such as a lambda a helper calls or `tf.map_fn` runs, still runs
				// within the function's trace, so its reads count too; with no call site here, its result colors nothing.
				for (CGNode candidate : NumpyParameterFlowAnalysis.nestedNodes(this.callGraph, node, lexicalValues.keySet(),
						lexicalShapes.keySet())) {
					ScanResult nested = this.scan(candidate, Map.of(), Map.of(),
							NumpyParameterFlowAnalysis.enclosingNames(candidate, lexicalValues),
							NumpyParameterFlowAnalysis.enclosingNames(candidate, lexicalShapes));
					reads.addAll(nested.reads());
					rankReads.addAll(nested.rankReads());
				}

				if (worklist.isEmpty())
					break;
			}

			int valueNumber = worklist.pop();
			boolean valueColored = valueProvenance.containsKey(valueNumber);

			for (Iterator<SSAInstruction> uses = defUse.getUses(valueNumber); uses.hasNext();) {
				SSAInstruction use = uses.next();

				// A lexical write publishes the value to the nested functions that read the variable (issue 1061), so the variable
				// takes the value's color, and its reads in this node inherit it.
				if (use instanceof AstLexicalWrite write) {
					for (Access access : write.getAccesses())
						if (access.valueNumber() == valueNumber) {
							Pair<String, String> name = access.getName();

							if (valueColored) {
								Set<Integer> existing = lexicalValues.get(name);
								Set<Integer> merged = new TreeSet<>(valueProvenance.get(valueNumber));

								if (existing != null)
									merged.addAll(existing);

								if (!merged.equals(existing)) {
									lexicalValues.put(name, merged);
									lexicalShapes.remove(name);
									colorLexicalReads(ir, name, merged, null, valueProvenance, shapeDescriptors, worklist);
								}
							} else if (shapeDescriptors.containsKey(valueNumber) && !lexicalValues.containsKey(name)) {
								AxisRead existing = lexicalShapes.get(name);
								AxisRead joined = AxisRead.join(existing, shapeDescriptors.get(valueNumber));

								if (!joined.equals(existing)) {
									lexicalShapes.put(name, joined);
									colorLexicalReads(ir, name, null, joined, valueProvenance, shapeDescriptors, worklist);
								}
							}
						}

					continue;
				}

				if (use instanceof PythonPropertyRead read && read.getObjectRef() == valueNumber) {
					String member = Util.resolveStringConstant(node, read.getMemberRef(), this.pointerAnalysis);

					// A `dtype` read is a trace-time constant: launder.
					if (DTYPE_MEMBER_NAME.equals(member))
						continue;

					// A static `.shape` read of a parameter-derived tensor: the event of interest. The provenance is the tensor's
					// source-parameter set; the descriptor initially covers every axis. A `get_shape` read colors the bound method, whose
					// call the invoke handling forwards to the call result, the shape itself.
					if ((SHAPE_MEMBER_NAME.equals(member) || GET_SHAPE_MEMBER_NAME.equals(member)) && valueColored) {
						AxisRead descriptor = new AxisRead(valueProvenance.get(valueNumber), null);

						for (int d = 0; d < read.getNumberOfDefs(); d++)
							colorShape(read.getDef(d), descriptor, valueProvenance, shapeDescriptors, worklist);

						continue;
					}

					// A rank-sensitive member read on a shape vector (`as_list`, `rank`, `ndims`): record a rank-only requirement
					// (#809). `rank`/`ndims` yield a trace-time integer constant under a known rank, so their results launder;
					// `as_list`'s result is the dimension list itself, so it keeps the receiver's taint (here, on the bound-method
					// value, which the invoke handling forwards to the call result).
					if (!valueColored && shapeDescriptors.containsKey(valueNumber) && member != null
							&& RANK_SENSITIVE_MEMBER_NAMES.contains(member)) {
						AxisRead base = shapeDescriptors.get(valueNumber);
						rankReads.add(new AxisRead(base.parameterOrdinals(), null));

						if (AS_LIST_MEMBER_NAME.equals(member))
							for (int d = 0; d < read.getNumberOfDefs(); d++)
								colorShape(read.getDef(d), base, valueProvenance, shapeDescriptors, worklist);

						continue;
					}

					// A constant subscript of a shape vector extracts one dimension: narrow the descriptor to that axis. A negative
					// index stays negative; the consumer resolves it against the spec's own rank. Subscripting an already-narrowed
					// vector (the `x.shape[-2:]` then `dims[0]` idiom) composes: the index selects within the covered run, whose
					// order is ascending, not within the original shape.
					if (!valueColored && shapeDescriptors.containsKey(valueNumber)) {
						Integer index = this.resolveIntConstant(node, read.getMemberRef(), defUse);
						AxisRead base = shapeDescriptors.get(valueNumber);
						AxisRead narrowed;

						// A constant subscript of a loop's element, such as the `i, d` unpacking of `for i, d in enumerate(x.shape)`,
						// selects a position in the element, not an axis of the shape (issue 1386). Position 0 of an `enumerate` element
						// is its index, a count that is never None whatever the shape's extents, so it carries no dimension, as the
						// index of `range(len(x.shape))` carries none. Any other position may be any axis.
						if (isLoopElement(valueNumber, defUse)) {
							if (Integer.valueOf(0).equals(index) && this.enumerates(node, valueNumber, defUse))
								continue;

							narrowed = new AxisRead(base.parameterOrdinals(), null);
						} else if (index == null)
							narrowed = new AxisRead(base.parameterOrdinals(), null);
						else if (base.axes() == null)
							narrowed = new AxisRead(base.parameterOrdinals(), Set.of(index));
						else
							narrowed = new AxisRead(base.parameterOrdinals(), composeSubscript(base.axes(), index));

						for (int d = 0; d < read.getNumberOfDefs(); d++)
							colorShape(read.getDef(d), narrowed, valueProvenance, shapeDescriptors, worklist);

						continue;
					}
				}

				// A shape-tainted key of a subscript is a sink. Under a wildcard the key is, or holds, None, which no receiver takes as
				// the integer it was: NumPy and TensorFlow take None in an index as a new axis, a list raises, and a dictionary looks up
				// another key. Nothing need raise, so the subscript silently computes something else. The key is the dimension itself
				// (`m[d]`, issue 1386), a tuple holding it (`m[d, 0]`, `m[d, :] = v`), or a slice object bounded by it (`m[:d] = v`,
				// issue 811), the key a store into a slice passes to `__setitem__` (wala/ML#1130). A write into a tuple or a slice
				// object colors it (below). The key's color stops here: a subscript's result is no dimension. A subscript of a shape
				// vector itself is no sink but the vector's narrowing: iterating `x.shape` reads it keyed by the loop's cursor, which
				// carries the vector's taint.
				if (use instanceof ReflectiveMemberAccess access && access.getMemberRef() == valueNumber && !valueColored
						&& shapeDescriptors.containsKey(valueNumber)
						&& !isShapeVector(access.getObjectRef(), valueProvenance, shapeDescriptors)) {
					reads.add(shapeDescriptors.get(valueNumber));
					continue;
				}

				// A shape-tainted value written into a container (a reshape target list under construction) colors the container.
				if (use instanceof PythonPropertyWrite write && !valueColored && shapeDescriptors.containsKey(valueNumber)
						&& write.getValue() == valueNumber) {
					colorShape(write.getObjectRef(), shapeDescriptors.get(valueNumber), valueProvenance, shapeDescriptors, worklist);
					continue;
				}

				// Iterating a shape vector (a `for` over `x.shape`) raises on an unknown rank and yields the dimensions otherwise: a
				// rank-only requirement, like `len` (#809), whose products are the dimensions themselves and keep the taint at lost
				// coverage for per-axis consumption downstream (issue 882). Tuple-unpacking is not this surface: it lowers to
				// constant-index property reads in this IR, reaching the sinks through the subscript narrowing above, which takes an
				// unpacked loop element as any axis, and an `enumerate` index as none (issue 1386).
				if (use instanceof EachElementGetInstruction each && !valueColored && shapeDescriptors.containsKey(valueNumber)
						&& each.getUse(0) == valueNumber) {
					AxisRead base = shapeDescriptors.get(valueNumber);
					AxisRead widened = new AxisRead(base.parameterOrdinals(), null);
					rankReads.add(widened);

					for (int d = 0; d < each.getNumberOfDefs(); d++)
						colorShape(each.getDef(d), widened, valueProvenance, shapeDescriptors, worklist);

					continue;
				}

				if (use instanceof PythonInvokeInstruction invoke) {
					if (this.handleInvoke(node, invoke, defUse, valueNumber, valueColored, valueProvenance, shapeDescriptors, worklist,
							reads, rankReads))
						continue;

					// Cross into user-defined callees, carrying each tainted argument's color to the corresponding parameter slot.
					InterproceduralOutcome outcome = this.crossIntoCallees(node, invoke, valueProvenance, shapeDescriptors, reads,
							rankReads, lexicalValues, lexicalShapes);

					if (outcome.valueEscaped())
						valueEscapes = true;

					for (int d = 0; d < invoke.getNumberOfDefs(); d++) {
						int def = invoke.getDef(d);

						if (outcome.resultProvenance() != null)
							colorValue(def, outcome.resultProvenance(), valueProvenance, shapeDescriptors, worklist);
						else if (outcome.resultDescriptor() != null)
							colorShape(def, outcome.resultDescriptor(), valueProvenance, shapeDescriptors, worklist);
					}

					continue;
				}

				if (use instanceof SSAReturnInstruction) {
					if (valueColored) {
						valueEscapes = true;
						returnProvenance = returnProvenance == null ? valueProvenance.get(valueNumber)
								: AxisRead.join(new AxisRead(returnProvenance, null), new AxisRead(valueProvenance.get(valueNumber), null))
										.parameterOrdinals();
					} else if (shapeDescriptors.containsKey(valueNumber))
						returnDescriptor = AxisRead.join(returnDescriptor, shapeDescriptors.get(valueNumber));

					continue;
				}

				// Integer arithmetic over a statically-read dimension is a sink: a wildcard axis is None at trace time, and arithmetic
				// on None raises. Every unary operator is one: `-`, `+` and `~` raise on None, and `not` answers True where a known
				// extent answered False.
				if ((use instanceof SSABinaryOpInstruction binary && isArithmeticOperator(binary) || use instanceof SSAUnaryOpInstruction)
						&& !valueColored && shapeDescriptors.containsKey(valueNumber)) {
					reads.add(shapeDescriptors.get(valueNumber));

					// The arithmetic result is itself dimension-derived; keep tracking it toward further sinks.
					for (int d = 0; d < use.getNumberOfDefs(); d++)
						colorShape(use.getDef(d), shapeDescriptors.get(valueNumber), valueProvenance, shapeDescriptors, worklist);

					continue;
				}

				// A statically-read dimension decides a branch: a sink. The comparison itself does not raise under a wildcard, which
				// is why comparisons were once excluded; it yields the wrong answer, and the branch it decides then does whatever it
				// does, up to and including raising. See COMPARISON_OPERATOR_NAMES.
				//
				// The test is on the BRANCH rather than on a comparison instruction because `if a != b` lowers to a conditional
				// branch carrying the operator, so the dimension is an operand of the branch and no comparison instruction is
				// produced at all. Testing a comparison instruction instead finds nothing, which is what a first attempt here did.
				// A comparison whose value is merely returned does produce one, and it decides no branch, so it stays unflagged.
				// Restricted to a descriptor naming specific axes. Iterating a shape vector lowers to a conditional branch on the
				// loop cursor, which carries the vector's taint with coverage lost (`axes` null, meaning any axis). That surface is
				// rank-sensitive and extent-insensitive: it raises on an unknown rank and tolerates a known one with dynamic axes,
				// which is why `ranked_iter` resolves. Branching on a whole shape vector is not branching on a dimension.
				//
				// The cost is a lost-coverage descriptor reaching a branch, which this does not flag. That direction is deliberate
				// here even though the surrounding analysis widens toward declining elsewhere: a rank-only read is common and safe,
				// so flagging it would decline working functions for a hazard they do not have.
				if (use instanceof SSAConditionalBranchInstruction branch && isComparisonOperator(branch) && !valueColored
						&& shapeDescriptors.containsKey(valueNumber) && shapeDescriptors.get(valueNumber).axes() != null) {
					reads.add(shapeDescriptors.get(valueNumber));
					continue;
				}

				// Any other instruction: a value-tainted operand escapes onward and the definitions inherit its color; a shape-tainted
				// operand propagates its descriptor.
				if (valueColored) {
					valueEscapes = true;

					for (int d = 0; d < use.getNumberOfDefs(); d++)
						colorValue(use.getDef(d), valueProvenance.get(valueNumber), valueProvenance, shapeDescriptors, worklist);
				} else {
					AxisRead descriptor = shapeDescriptors.get(valueNumber);

					for (int d = 0; d < use.getNumberOfDefs(); d++)
						colorShape(use.getDef(d), descriptor, valueProvenance, shapeDescriptors, worklist);
				}
			}
		}

		ScanResult result = new ScanResult(reads, rankReads, valueEscapes, returnDescriptor, returnProvenance);
		this.memo.put(key, result);
		return result;
	}

	/**
	 * Colors the definitions of this IR's lexical reads of {@code name} (issue 1061): with value taint carrying {@code provenance} when it
	 * is non-null, and otherwise with shape taint carrying {@code descriptor}.
	 */
	private static void colorLexicalReads(IR ir, Pair<String, String> name, Set<Integer> provenance, AxisRead descriptor,
			Map<Integer, Set<Integer>> valueProvenance, Map<Integer, AxisRead> shapeDescriptors, Deque<Integer> worklist) {
		for (SSAInstruction instruction : ir.getInstructions())
			if (instruction instanceof AstLexicalRead read)
				for (Access access : read.getAccesses())
					if (access.getName().equals(name))
						if (provenance != null)
							colorValue(access.valueNumber(), provenance, valueProvenance, shapeDescriptors, worklist);
						else
							colorShape(access.valueNumber(), descriptor, valueProvenance, shapeDescriptors, worklist);
	}

	/**
	 * Handles the invoke-instruction cases that need no callee descent: laundering ({@code tf.shape}/{@code size}/{@code rank}), slice
	 * narrowing, static {@code K.int_shape}, the rank-only {@code K.ndim}, the sink tests ({@code tf.reshape}/{@code tf.range} targets;
	 * {@code add_weight}), the {@code as_list()} and {@code get_shape()} call-result forwarding, and the rank-sensitive {@code len} sink
	 * (#809). Returns true iff the invoke was fully handled here.
	 */
	private boolean handleInvoke(CGNode node, PythonInvokeInstruction invoke, DefUse defUse, int valueNumber, boolean valueColored,
			Map<Integer, Set<Integer>> valueProvenance, Map<Integer, AxisRead> shapeDescriptors, Deque<Integer> worklist,
			Set<AxisRead> reads, Set<AxisRead> rankReads) {
		// A parameter-derived value applied to a built-in Keras layer is a rank-only requirement
		// (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/883): the layer's build reads a static axis off the
		// input shape (Conv2D the channel axis, Dense the last dimension), so an unknown-rank spec raises before the body runs,
		// while a known rank with wildcard axes is exactly what the layers admit. Ordinary modeled ops (tf.abs, tf.reshape) resolve
		// to function endpoints rather than keras-class ones and stay outside the predicate. Recording falls through so the value's
		// escape and result coloring stay as before.
		if (valueColored && this.invokesBuiltInKerasLayer(node, invoke))
			for (int j = 1; j < invoke.getNumberOfUses(); j++)
				if (invoke.getUse(j) == valueNumber) {
					rankReads.add(new AxisRead(valueProvenance.get(valueNumber), null));
					break;
				}

		// A parameter-derived value passed where a TensorFlow op requires its static rank is a rank-only requirement too (issue 1150),
		// recorded like the layer's above and falling through, since the op's other arguments may still be sinks below.
		if (valueColored && this.passesToRankRequiringArgument(node, invoke, valueNumber))
			rankReads.add(new AxisRead(valueProvenance.get(valueNumber), null));

		String fqn = Util.resolveCalleeFullyQualifiedName(node, invoke.getUse(0), defUse, this.pointerAnalysis);

		// A dynamic shape read returns a tensor, valid under a wildcard: launder entirely.
		if (fqn != null && DYNAMIC_SHAPE_OP_FQNS.contains(fqn))
			return true;

		// Calling a shape-tainted `as_list` bound method: the result is the dimension list itself, inheriting the receiver's
		// descriptor for per-axis consumption downstream (the rank-only requirement was recorded at the member read). Calling a
		// shape-tainted `get_shape` bound method returns the shape, which inherits the tensor's descriptor as `.shape` does (#1338).
		if (!valueColored && invoke.getUse(0) == valueNumber && shapeDescriptors.containsKey(valueNumber)
				&& defUse.getDef(valueNumber) instanceof PythonPropertyRead calleeRead
				&& FORWARDING_MEMBER_NAMES.contains(Util.resolveStringConstant(node, calleeRead.getMemberRef(), this.pointerAnalysis))) {
			for (int d = 0; d < invoke.getNumberOfDefs(); d++)
				colorShape(invoke.getDef(d), shapeDescriptors.get(valueNumber), valueProvenance, shapeDescriptors, worklist);

			return true;
		}

		// `len(shape)` raises on an unknown-rank shape and is a trace-time integer constant otherwise: a rank-only sink whose
		// result launders (#809).
		if (!valueColored && invokesBuiltin(invoke, defUse, LEN_BUILTIN_NAME) && shapeDescriptors.containsKey(valueNumber)) {
			for (int j = 1; j < invoke.getNumberOfUses(); j++)
				if (invoke.getUse(j) == valueNumber) {
					AxisRead descriptor = shapeDescriptors.get(valueNumber);
					rankReads.add(new AxisRead(descriptor.parameterOrdinals(), null));
					return true;
				}
		}

		// A shape-target op consuming a statically-read dimension (directly or through its target list) is a sink.
		if (fqn != null && SHAPE_TARGET_OP_FQNS.contains(fqn)) {
			recordShapeArguments(invoke, shapeDescriptors, reads);
			return true;
		}

		// An op taking a shape, a count or a fill value consuming a statically-read dimension in any argument a dimension can fill is a
		// sink, whether the None raises or changes the op's meaning (issue 1058 and
		// https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1066).
		ShapeArguments shapeArguments = fqn == null ? null : SHAPE_ARGUMENT_OPS.get(fqn);

		if (shapeArguments != null) {
			recordShapeArguments(invoke, shapeArguments, shapeDescriptors, reads);
			return true;
		}

		// A Python builtin requiring an integer consuming a statically-read dimension is a sink (issue 1058).
		if (INTEGER_BUILTIN_NAMES.stream().anyMatch(name -> invokesBuiltin(invoke, defUse, name))) {
			recordShapeArguments(invoke, shapeDescriptors, reads);
			return true;
		}

		// A NumPy call consuming a statically-read dimension (directly or through its shape tuple) is a sink: under a wildcard the
		// dimension is None at trace time, which NumPy rejects as a size (issue 882, the position-encoding consumption) or as a count
		// (`np.arange`, `np.linspace`'s `num`, `np.eye`, `np.tile`), or silently reads as absent (`np.random.uniform(size=None)` returns a
		// scalar). Any NumPy call counts rather than an enumerated set, since NumPy computes on Python values and has no use for a None
		// extent; a dimension only reaches the sink when it is read statically, and the precondition withholds the signature only when the
		// signature leaves that axis unresolved (issue 1062).
		if (this.isNumpyCall(node, invoke.getUse(0), defUse)) {
			recordShapeArguments(invoke, shapeDescriptors, reads);
			return true;
		}

		// `K.int_shape(x)` is a static read of `x`'s shape, like `x.shape`.
		if (valueColored && isMemberCall(invoke, defUse, INT_SHAPE_MEMBER_NAME, node, this.pointerAnalysis)) {
			AxisRead descriptor = new AxisRead(valueProvenance.get(valueNumber), null);

			for (int d = 0; d < invoke.getNumberOfDefs(); d++)
				colorShape(invoke.getDef(d), descriptor, valueProvenance, shapeDescriptors, worklist);

			return true;
		}

		// `K.ndim(x)` reads `x`'s rank, like `x.shape.rank`: a rank-only requirement whose integer result launders (#1335).
		if (valueColored && isMemberCall(invoke, defUse, NDIM_MEMBER_NAME, node, this.pointerAnalysis))
			for (int j = 1; j < invoke.getNumberOfUses(); j++)
				if (invoke.getUse(j) == valueNumber) {
					rankReads.add(new AxisRead(valueProvenance.get(valueNumber), null));
					return true;
				}

		// `add_weight(..., shape=...)` requires Python integer extents: a sink for any statically-read dimension among its arguments.
		if (isMemberCall(invoke, defUse, ADD_WEIGHT_MEMBER_NAME, node, this.pointerAnalysis)) {
			recordShapeArguments(invoke, shapeDescriptors, reads);
			return true;
		}

		if (!valueColored && invokesSliceBuiltin(invoke, defUse) && shapeDescriptors.containsKey(valueNumber)) {
			// A `x[a:b:c]` subscript of a shape vector narrows the covered axes; of a tensor value it yields a sub-tensor (the
			// generic invoke handling keeps the value color).
			if (invoke.getNumberOfUses() > 1 && invoke.getUse(1) == valueNumber) {
				AxisRead base = shapeDescriptors.get(valueNumber);
				// Slicing an already-narrowed vector is not composed (mirroring the numpy walk's policy): coverage drops to
				// unknown, the conservative direction here.
				Set<Integer> dims = base.axes() == null ? this.resolveSliceAxes(node, invoke, defUse) : null;
				AxisRead narrowed = new AxisRead(base.parameterOrdinals(), dims);

				for (int d = 0; d < invoke.getNumberOfDefs(); d++)
					colorShape(invoke.getDef(d), narrowed, valueProvenance, shapeDescriptors, worklist);

				return true;
			}

			// A statically-read dimension flowing into a slice BOUND is a sink: under a wildcard the bound is None, and `[:None]`
			// silently means "to the end", the DynamicPositionEmbedding misbehavior of issue 811, so this consumption must decline
			// even though it never raises. An extended slice read, `m[d, :]`, passes each of its keys after the receiver, so a
			// dimension there is an index, which None turns into a new axis (issue 1386): a sink in any position.
			for (int j = 2; j < invoke.getNumberOfUses(); j++)
				if (invoke.getUse(j) == valueNumber) {
					reads.add(shapeDescriptors.get(valueNumber));
					return true;
				}
		}

		return false;
	}

	/**
	 * True iff {@code invoke} may invoke a TensorFlow op of {@link #RANK_REQUIRING_OPS}, as the engine names the APIs it invokes, and
	 * passes {@code value} as that op's rank-requiring argument, by position or by keyword. Behind a starred argument the positions are not
	 * aligned, so a value passed there may be the argument and is taken to be.
	 *
	 * @param node The call-graph node whose IR contains the call.
	 * @param invoke The call.
	 * @param value The value number of the argument.
	 * @return True iff {@code value} is a rank-requiring argument of an op {@code invoke} may invoke.
	 */
	private boolean passesToRankRequiringArgument(CGNode node, PythonInvokeInstruction invoke, int value) {
		for (String api : TensorFlowApis.of(this.builder, node, invoke)) {
			ShapeArguments arguments = RANK_REQUIRING_OPS.get(api);

			if (arguments == null)
				continue;

			// The callee is the invoke's first use, so the argument at index i is use i + 1. A starred argument at or before that use
			// spreads an unknown number of values, so the use there need not be the argument the op receives in that position. The slot is
			// not compared then: the value is taken to reach it if it is passed at or after the first starred argument, the direction
			// that withholds rather than emits.
			int starred = invoke.firstStarredPosition();

			for (int position : arguments.positions())
				if (starred != -1 && starred <= position + 1) {
					for (int use = starred; use < invoke.getNumberOfPositionalParameters(); use++)
						if (invoke.getUse(use) == value)
							return true;
				} else if (position + 1 < invoke.getNumberOfPositionalParameters() && invoke.getUse(position + 1) == value)
					return true;

			for (String keyword : arguments.keywords())
				if (invoke.getKeywords().contains(keyword) && invoke.getUse(keyword) == value)
					return true;
		}

		return false;
	}

	/**
	 * True iff {@code callee} is a member of the numpy module, reached through an attribute chain rooted at it ({@code np.arange},
	 * {@code np.random.uniform}).
	 *
	 * @param node The call-graph node whose IR contains the call.
	 * @param callee The value number of the called function.
	 * @param defUse The def-use chains of {@code node}'s IR.
	 * @return True iff {@code callee} is a numpy member.
	 */
	private boolean isNumpyCall(CGNode node, int callee, DefUse defUse) {
		if (!(defUse.getDef(callee) instanceof PythonPropertyRead read))
			return false;

		return Util.isNumpyModule(node, read.getObjectRef(), defUse, this.pointerAnalysis)
				|| this.isNumpyCall(node, read.getObjectRef(), defUse);
	}

	/** Records every shape-tainted argument of {@code invoke} as a consumed {@link AxisRead}. */
	private static void recordShapeArguments(PythonInvokeInstruction invoke, Map<Integer, AxisRead> shapeDescriptors, Set<AxisRead> reads) {
		for (int j = 1; j < invoke.getNumberOfUses(); j++) {
			AxisRead descriptor = shapeDescriptors.get(invoke.getUse(j));

			if (descriptor != null)
				reads.add(descriptor);
		}
	}

	/**
	 * Records the statically-read dimensions {@code invoke} passes in {@code arguments}.
	 *
	 * @param invoke The call.
	 * @param arguments The positional indices and keyword names to read.
	 * @param shapeDescriptors The statically-read dimensions by value number.
	 * @param reads The reads, to which each one found is added.
	 */
	private static void recordShapeArguments(PythonInvokeInstruction invoke, ShapeArguments arguments,
			Map<Integer, AxisRead> shapeDescriptors, Set<AxisRead> reads) {
		// The callee is the invoke's first use, so the argument at index i is use i + 1.
		for (int position : arguments.positions())
			if (position + 1 < invoke.getNumberOfPositionalParameters()) {
				AxisRead descriptor = shapeDescriptors.get(invoke.getUse(position + 1));

				if (descriptor != null)
					reads.add(descriptor);
			}

		for (String keyword : arguments.keywords())
			if (invoke.getKeywords().contains(keyword)) {
				AxisRead descriptor = shapeDescriptors.get(invoke.getUse(keyword));

				if (descriptor != null)
					reads.add(descriptor);
			}
	}

	/** The outcome of descending into an invoke's user-defined callees. */
	private record InterproceduralOutcome(boolean valueEscaped, Set<Integer> resultProvenance, AxisRead resultDescriptor) {
	}

	/**
	 * Crosses into {@code invoke}'s user-defined callees, seeding tainted argument slots, accumulating their sinks into {@code reads}, and
	 * deriving the call-site result's color: value provenance when a value-tainted argument reached a non-shape use (or the callee is a
	 * library summary), else the callees' returned shape descriptor. The callees inherit the caller's lexical taint (issue 1061).
	 */
	private InterproceduralOutcome crossIntoCallees(CGNode node, PythonInvokeInstruction invoke, Map<Integer, Set<Integer>> valueProvenance,
			Map<Integer, AxisRead> shapeDescriptors, Set<AxisRead> reads, Set<AxisRead> rankReads,
			Map<Pair<String, String>, Set<Integer>> lexicalValues, Map<Pair<String, String>, AxisRead> lexicalShapes) {
		Map<Integer, Set<Integer>> valueSlots = new TreeMap<>();
		Map<Integer, AxisRead> shapeSlots = new TreeMap<>();

		for (int j = 1; j < invoke.getNumberOfUses(); j++) {
			int argument = invoke.getUse(j);

			if (valueProvenance.containsKey(argument))
				valueSlots.put(j, valueProvenance.get(argument));
			else if (shapeDescriptors.containsKey(argument))
				shapeSlots.put(j, shapeDescriptors.get(argument));
		}

		if (valueSlots.isEmpty() && shapeSlots.isEmpty())
			return new InterproceduralOutcome(false, null, null);

		boolean analyzedCallee = false;
		boolean calleeValueEscapes = false;
		// True iff a target's body can't say how the result derives from the arguments.
		boolean resultSuppliedAtCall = false;
		AxisRead calleeReturnDescriptor = null;
		Set<Integer> calleeReturnProvenance = null;

		for (CGNode target : this.callGraph.getPossibleTargets(node, invoke.getCallSite())) {
			if (Util.isTensorFlowNode(target))
				continue;

			IR targetIr = target.getIR();

			if (targetIr == null)
				continue;

			if (NumpyParameterFlowAnalysis.returnsNoValueFromSummary(target)) {
				resultSuppliedAtCall = true;
				continue;
			}

			int[] targetParameters = targetIr.getSymbolTable().getParameterValueNumbers();
			Map<Integer, Set<Integer>> targetValueSeed = new HashMap<>();
			Map<Integer, AxisRead> targetShapeSeed = new HashMap<>();

			valueSlots.forEach((slot, provenance) -> {
				if (slot < targetParameters.length)
					targetValueSeed.put(targetParameters[slot], provenance);
			});

			shapeSlots.forEach((slot, descriptor) -> {
				if (slot < targetParameters.length)
					targetShapeSeed.put(targetParameters[slot], descriptor);
			});

			if (targetValueSeed.isEmpty() && targetShapeSeed.isEmpty())
				continue;

			analyzedCallee = true;

			ScanResult result = this.scan(target, targetValueSeed, targetShapeSeed,
					NumpyParameterFlowAnalysis.enclosingNames(target, lexicalValues),
					NumpyParameterFlowAnalysis.enclosingNames(target, lexicalShapes));

			reads.addAll(result.reads());
			rankReads.addAll(result.rankReads());

			if (result.valueEscapes())
				calleeValueEscapes = true;

			if (result.returnDescriptor() != null)
				calleeReturnDescriptor = AxisRead.join(calleeReturnDescriptor, result.returnDescriptor());

			if (result.returnProvenance() != null)
				calleeReturnProvenance = calleeReturnProvenance == null ? result.returnProvenance()
						: AxisRead.join(new AxisRead(calleeReturnProvenance, null), new AxisRead(result.returnProvenance(), null))
								.parameterOrdinals();
		}

		// A library or unanalyzed callee consuming a value-tainted argument yields a parameter-derived value (e.g. `tf.pad(x, ...)`);
		// an analyzed callee's returned taints flow to the result. A returned shape descriptor is preferred over value provenance only
		// when no value provenance returned, keeping value color dominant. A summary that returns no value is a library callee whose
		// result the engine supplies at the call, so the arguments' provenance reaches the result beside whatever another target returns.
		Set<Integer> mergedValueProvenance = null;

		if (!valueSlots.isEmpty() && (!analyzedCallee || resultSuppliedAtCall || calleeValueEscapes && calleeReturnProvenance == null)) {
			mergedValueProvenance = new TreeSet<>();

			for (Set<Integer> provenance : valueSlots.values())
				mergedValueProvenance.addAll(provenance);

			if (calleeReturnProvenance != null)
				mergedValueProvenance.addAll(calleeReturnProvenance);
		} else if (calleeReturnProvenance != null)
			mergedValueProvenance = calleeReturnProvenance;

		boolean valueEscaped = !valueSlots.isEmpty() && (!analyzedCallee || resultSuppliedAtCall || calleeValueEscapes);

		return new InterproceduralOutcome(valueEscaped, mergedValueProvenance,
				mergedValueProvenance == null ? calleeReturnDescriptor : null);
	}

	/** Colors {@code value} with value taint carrying {@code provenance} (value dominates shape) and enqueues on change. */
	private static void colorValue(int value, Set<Integer> provenance, Map<Integer, Set<Integer>> valueProvenance,
			Map<Integer, AxisRead> shapeDescriptors, Deque<Integer> worklist) {
		Set<Integer> incoming = provenance == null ? Set.of() : provenance;

		shapeDescriptors.remove(value);
		Set<Integer> existing = valueProvenance.get(value);

		if (existing == null) {
			valueProvenance.put(value, incoming);
			worklist.push(value);
		} else if (!existing.containsAll(incoming)) {
			Set<Integer> merged = new TreeSet<>(existing);
			merged.addAll(incoming);
			valueProvenance.put(value, merged);
			worklist.push(value);
		}
	}

	/** Colors {@code value} with shape taint carrying {@code descriptor}, joining by union, unless it is value-tainted. */
	private static void colorShape(int value, AxisRead descriptor, Map<Integer, Set<Integer>> valueProvenance,
			Map<Integer, AxisRead> shapeDescriptors, Deque<Integer> worklist) {
		if (valueProvenance.containsKey(value))
			return;

		AxisRead existing = shapeDescriptors.get(value);
		AxisRead joined = AxisRead.join(existing, descriptor);

		if (!joined.equals(existing)) {
			shapeDescriptors.put(value, joined);
			worklist.push(value);
		}
	}

	/** True iff {@code branch} tests a comparison (see {@link #COMPARISON_OPERATOR_NAMES}). */
	private static boolean isComparisonOperator(SSAConditionalBranchInstruction branch) {
		return COMPARISON_OPERATOR_NAMES.contains(String.valueOf(branch.getOperator()).toLowerCase());
	}

	/** True iff {@code binary}'s operator is integer arithmetic (see {@link #ARITHMETIC_OPERATOR_NAMES}). */
	private static boolean isArithmeticOperator(SSABinaryOpInstruction binary) {
		return ARITHMETIC_OPERATOR_NAMES.contains(String.valueOf(binary.getOperator()).toLowerCase());
	}

	/** True iff {@code invoke}'s callee is a property read of {@code memberName} (e.g. {@code self.add_weight}, {@code K.int_shape}). */
	private static boolean isMemberCall(PythonInvokeInstruction invoke, DefUse defUse, String memberName, CGNode node,
			PointerAnalysis<InstanceKey> pointerAnalysis) {
		SSAInstruction def = defUse.getDef(invoke.getUse(0));

		if (!(def instanceof PythonPropertyRead read))
			return false;

		return memberName.equals(Util.resolveStringConstant(node, read.getMemberRef(), pointerAnalysis));
	}

	/**
	 * True iff {@code value} carries shape taint and no value taint: a shape vector or a dimension read from one.
	 *
	 * @param value The value number.
	 * @param valueProvenance The value-tainted values.
	 * @param shapeDescriptors The shape-tainted values.
	 * @return True iff {@code value} is shape-tainted only.
	 */
	private static boolean isShapeVector(int value, Map<Integer, Set<Integer>> valueProvenance, Map<Integer, AxisRead> shapeDescriptors) {
		return shapeDescriptors.containsKey(value) && !valueProvenance.containsKey(value);
	}

	/**
	 * True iff {@code value} is a loop's element: the result of the {@code next} call on an {@code iter} call's result that a {@code for}
	 * lowers to, both marked by the engine as the iteration protocol (wala/ML#1131), unlike a {@code next} call the program makes itself.
	 *
	 * @param value The value number.
	 * @param defUse The def-use of the node defining {@code value}.
	 * @return True iff {@code value} is a loop's element.
	 */
	private static boolean isLoopElement(int value, DefUse defUse) {
		return defUse.getDef(value) instanceof PythonInvokeInstruction next && next.isIterationProtocol()
				&& defUse.getDef(next.getUse(1)) instanceof PythonInvokeInstruction iter && iter.isIterationProtocol();
	}

	/**
	 * True iff the loop element {@code element} iterates the result of an {@code enumerate} call.
	 *
	 * @param node The node defining {@code element}.
	 * @param element The loop element's value number, per {@link #isLoopElement(int, DefUse)}.
	 * @param defUse The def-use of {@code node}.
	 * @return True iff {@code element} is an element of an {@code enumerate} result.
	 */
	private boolean enumerates(CGNode node, int element, DefUse defUse) {
		SSAInstruction next = defUse.getDef(element);
		SSAInstruction iter = defUse.getDef(next.getUse(1));
		return defUse.getDef(iter.getUse(1)) instanceof PythonInvokeInstruction enumerate
				&& this.callsBuiltin(node, enumerate, PythonTypes.ENUMERATE_BUILTIN);
	}

	/**
	 * True iff {@code invoke} calls the builtin whose summary class is {@code builtin}, by every call target's declaring class.
	 *
	 * @param node The node containing {@code invoke}.
	 * @param invoke The call.
	 * @param builtin The builtin's summary class.
	 * @return True iff every target of {@code invoke} is declared by {@code builtin}, and there is one.
	 */
	private boolean callsBuiltin(CGNode node, PythonInvokeInstruction invoke, TypeReference builtin) {
		Set<CGNode> targets = this.callGraph.getPossibleTargets(node, invoke.getCallSite());
		return !targets.isEmpty()
				&& targets.stream().allMatch(target -> builtin.equals(target.getMethod().getDeclaringClass().getReference()));
	}

	/** True iff {@code invoke} calls the built-in {@code slice} constructor (how a Python {@code x[a:b:c]} subscript is modeled). */
	private static boolean invokesSliceBuiltin(PythonInvokeInstruction invoke, DefUse defUse) {
		return invokesBuiltin(invoke, defUse, SLICE_BUILTIN_NAME);
	}

	/** True iff {@code invoke} calls the named built-in, resolved through the callee's lexical read. */
	private static boolean invokesBuiltin(PythonInvokeInstruction invoke, DefUse defUse, String name) {
		SSAInstruction def = defUse.getDef(invoke.getUse(0));

		if (!(def instanceof AstLexicalRead lexical))
			return false;

		Access[] accesses = lexical.getAccesses();
		return accesses.length > 0 && name.equals(accesses[0].getName().fst);
	}

	/**
	 * The axes covered by the slice in {@code invoke}: rank-free prefix ({@code [:k]}) and suffix ({@code [-k:]}) forms resolve to absolute
	 * and negative indices respectively; anything else (unknown bounds, non-unit stride) is {@code null} (unknown coverage), which the
	 * consumer treats conservatively.
	 */
	private Set<Integer> resolveSliceAxes(CGNode node, PythonInvokeInstruction invoke, DefUse defUse) {
		Integer start = invoke.getNumberOfUses() > 2 ? this.resolveIntConstant(node, invoke.getUse(2), defUse) : null;
		Integer stop = invoke.getNumberOfUses() > 3 ? this.resolveIntConstant(node, invoke.getUse(3), defUse) : null;
		Integer step = invoke.getNumberOfUses() > 4 ? this.resolveIntConstant(node, invoke.getUse(4), defUse) : null;

		if (step != null && step != 1)
			return null;

		Set<Integer> axes = new TreeSet<>();

		// A pure prefix [:k]: absolute indices 0..k-1.
		if ((start == null || start == 0) && stop != null && stop >= 0 && stop <= MAX_SLICE_EXTENT) {
			for (int i = 0; i < stop; i++)
				axes.add(i);

			return axes;
		}

		// A pure suffix [-k:]: negative indices resolved against the spec's rank by the consumer.
		if (start != null && start < 0 && start >= -MAX_SLICE_EXTENT && stop == null) {
			for (int i = start; i < 0; i++)
				axes.add(i);

			return axes;
		}

		return null;
	}

	/** The maximum slice extent modeled precisely; see {@link NumpyParameterFlowAnalysis}'s rationale. */
	private static final int MAX_SLICE_EXTENT = 32;

	/**
	 * The axis selected by subscripting a shape vector already narrowed to {@code covered} at {@code index}: the covered run is ordered
	 * ascending (a slice yields a pure prefix, suffix, or absolute range), and the subscript selects within that run, negative from its
	 * end. {@code null} (unknown coverage) when the subscript falls outside the run, the conservative direction.
	 *
	 * @param covered The covered axes of the narrowed vector.
	 * @param index The subscript into the narrowed vector.
	 * @return The selected axis as a singleton set, or {@code null} when the subscript falls outside the covered run.
	 */
	private static Set<Integer> composeSubscript(Set<Integer> covered, int index) {
		List<Integer> ordered = new ArrayList<>(new TreeSet<>(covered));
		int resolved = index < 0 ? ordered.size() + index : index;
		return resolved >= 0 && resolved < ordered.size() ? Set.of(ordered.get(resolved)) : null;
	}

	/** Resolves {@code value} in {@code node} to an integer constant; see {@link NumpyParameterFlowAnalysis#resolveIntConstant}. */
	private Integer resolveIntConstant(CGNode node, int value, DefUse defUse) {
		return NumpyParameterFlowAnalysis.resolveIntConstant(node, value, defUse, this.pointerAnalysis);
	}

	/** A stable memo key over the node and the seed maps. */
	private String renderMemoKey(CGNode node, Map<Integer, Set<Integer>> valueSeed, Map<Integer, AxisRead> shapeSeed,
			Map<Pair<String, String>, Set<Integer>> lexicalValueSeed, Map<Pair<String, String>, AxisRead> lexicalShapeSeed) {
		Map<Integer, String> values = new TreeMap<>();
		valueSeed.forEach((value, provenance) -> values.put(value, String.valueOf(new TreeSet<>(provenance))));
		Map<Integer, String> shapes = new TreeMap<>();
		shapeSeed.forEach((value, descriptor) -> shapes.put(value, renderDescriptor(descriptor)));
		Map<String, String> lexicalValues = new TreeMap<>();
		lexicalValueSeed.forEach((name, provenance) -> lexicalValues.put(name.toString(), String.valueOf(new TreeSet<>(provenance))));
		Map<String, String> lexicalShapes = new TreeMap<>();
		lexicalShapeSeed.forEach((name, descriptor) -> lexicalShapes.put(name.toString(), renderDescriptor(descriptor)));
		return this.callGraph.getNumber(node) + ":" + values + ":" + shapes + ":" + lexicalValues + ":" + lexicalShapes;
	}

	/** A stable rendering of {@code descriptor} for the memo key ({@code *} = unknown). */
	private static String renderDescriptor(AxisRead descriptor) {
		return (descriptor.parameterOrdinals() == null ? "*" : new TreeSet<>(descriptor.parameterOrdinals()).toString()) + "@"
				+ (descriptor.axes() == null ? "*" : new TreeSet<>(descriptor.axes()).toString());
	}
}
