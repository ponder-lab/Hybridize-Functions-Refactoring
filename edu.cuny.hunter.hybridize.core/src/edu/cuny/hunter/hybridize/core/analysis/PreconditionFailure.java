package edu.cuny.hunter.hybridize.core.analysis;

import java.util.Arrays;

public enum PreconditionFailure {
	CURRENTLY_NOT_HANDLED(1),

	/**
	 * Either there is no call to the function, there is a call but don't handle it, or something about decorators?.
	 */
	UNDETERMINABLE_SIDE_EFFECTS(3),

	HAS_PYTHON_SIDE_EFFECTS(4),

	HAS_NO_TENSOR_PARAMETERS(6),

	HAS_TENSOR_PARAMETERS(7),

	/**
	 * Functions that are recursive can't be hybridized. Also, de-hybridizing hybrid recursive functions may alter semantics.
	 */
	IS_RECURSIVE(8),

	/**
	 * Can't find the CG node corresponding to the function.
	 */
	CANT_APPROXIMATE_RECURSION(9),

	/**
	 * Either there is no call to the function, there is a call but don't handle it, or something about decorators?.
	 */
	UNDETERMINABLE_TENSOR_PARAMETER(10),

	/**
	 * We need a call graph node.
	 */
	UNDETERMINABLE_PRIMITIVE_PARAMETER(11),

	HAS_PRIMITIVE_PARAMETERS(12),

	/**
	 * P3 failure.
	 */
	HAS_NO_PRIMITIVE_PARAMETERS(13),

	/**
	 * The function's body performs no (transitive) TensorFlow tensor computation, so graph execution yields no benefit and hybridization is
	 * unnecessary. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/709.
	 */
	NO_TENSOR_COMPUTATION(14),

	/**
	 * The function's body (transitively) invokes an eager-only API (e.g. {@code Tensor.numpy()}), which raises under {@code tf.function}
	 * tracing, so hybridization would not preserve semantics. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/363.
	 */
	HAS_EAGER_ONLY_CALLS(15),

	/**
	 * The function's body (transitively) applies a numpy/scipy API to a value flowing from its parameters, which raises under
	 * {@code tf.function} tracing once the parameters become symbolic tensors, so hybridization would not preserve semantics. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/740.
	 */
	HAS_NUMPY_CALLS_ON_PARAMETERS(16),

	/**
	 * The function's body passes a non-string constant where a TensorFlow API declares its {@code name} parameter (e.g.,
	 * {@code tf.sqrt(x, tf.float32)}), or passes {@code None}, literally or through a parameter defaulting to it, where the API's own
	 * default name is a string (e.g., {@code tf.boolean_mask(x, mask, name=None)}). Eager execution never validates the name, but
	 * {@code tf.function} tracing opens a name scope with it and raises, so hybridization would not preserve semantics. Since tracing a
	 * function traces its callees, a function calling one of these, without passing the name such a callee forwards, fails too. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/814 and
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1087.
	 */
	HAS_INVALID_NAME_ARGUMENTS(17),

	/**
	 * The inferred input signature leaves unresolved (wildcard) a parameter axis that the function's body (transitively) reads statically
	 * and consumes where a Python integer is required (a weight shape, a reshape target, or integer arithmetic). Under the emitted
	 * signature such an axis is {@code None} at trace time, so the consumption raises or silently misbehaves; a dynamic read
	 * ({@code tf.shape(x)[i]}) is safe and does not disqualify. See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/811. Since
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/864, this failure is emitted only on the reconfiguration path,
	 * where replacing an existing signature is the only action available; the conversion path withholds the unwritable signature
	 * ({@code InferenceResult.AbsenceReason#WITHHELD_STATICALLY_READ_AXES}) and hybridizes with a bare decorator, matching the tool's
	 * behavior with inference off.
	 */
	HAS_UNRESOLVED_STATICALLY_READ_AXES(18),

	/**
	 * The function snapshots a model's variable collection ({@code trainable_variables}/{@code trainable_weights}) before the model's first
	 * invocation in its body and feeds the snapshot to an optimizer or gradient computation. A subclassed Keras model's collection is
	 * silently empty before its first build, so under tracing the initial trace captures the empty snapshot, the in-trace build engages
	 * {@code tf.function}'s variable-lifting re-trace, and optimizer slot creation lands on a non-first trace, raising the
	 * singleton-variable {@code ValueError}. Reading the collection after the forward pass (the pervasive beneficial idiom) is untouched:
	 * the ordering is the discriminator. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/822.
	 */
	HAS_STALE_VARIABLE_READS(19),

	/**
	 * The function's body iterates a parameter-derived, tensor-typed value with a Python {@code for}, passes it to a Python builtin that
	 * iterates it, such as {@code enumerate}, {@code zip} or {@code list} (the table is in {@code TensorIterationAnalysis}), or unpacks it,
	 * as in {@code h, w = img_shape}. Eagerly the elements are tensors and the iteration runs; under {@code tf.function} tracing the
	 * parameter is symbolic. A builtin that iterates a symbolic tensor raises {@code OperatorNotAllowedInGraphError} ({@code reversed}
	 * raises a {@code TypeError}), and so does unpacking one, which iterates it and which AutoGraph doesn't convert. AutoGraph converts a
	 * {@code for} directly over one to a {@code tf.while_loop}, which raises or traces to a different result when the body can't be staged:
	 * it mutates Python state, changes a loop-carried value's dtype or shape, returns inside the loop, or converts an element to a Python
	 * value. The check doesn't decide stageability, so it refuses every such loop. In-body {@code tf.range} loops are AutoGraph-supported
	 * and do not fire. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/830,
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1098,
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1137 and
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1292.
	 */
	HAS_TENSOR_PARAMETER_ITERATION(20),

	/**
	 * Every known call path to the function comes from hybridized code (the least-fixpoint caller coverage of issue 767), so its
	 * computation is already traced on every executed path and adding {@code tf.function} contributes only a redundant nested trace
	 * boundary. A benefit precondition with the allow-on-unknown polarity: unknown, module-level, or uncovered callers leave the function
	 * convertible, and only a determinate {@code TRUE} coverage blocks. Promoted from the phase-1 advisory on corpus evidence (four covered
	 * functions, each source-verified; the dead-caller semantics pinned first). See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/826.
	 */
	HAS_COVERED_CALLERS(21),

	/**
	 * A parameter's direct consumers impose more than one concrete eager-effective dtype (e.g., {@code W32 * x} beside {@code V64 * x}).
	 * Eager execution coerces a NumPy or Python argument at each op under the other operand's dtype, so the program runs; traced, the
	 * argument materializes at one dtype at the boundary, and any single {@code input_signature} breaks at least one op, so hybridization
	 * is declined. The singleton counterpart repairs instead of declining: the spec pins the one eager-effective dtype, whose boundary cast
	 * reproduces eager coercion (runtime-verified on the pinned TF 2.9.3). See
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/861, Case 1.
	 */
	HAS_CONFLICTING_EAGER_DTYPE_COERCIONS(22),

	/**
	 * Some call site passes the function a Keras <em>symbolic</em> tensor: a {@code KerasTensor}, the value {@code tf.keras.layers.Input}
	 * produces and the Functional API threads through layer applications. {@code tf.function} is one of the APIs {@code KerasTensor}
	 * explicitly refuses, so the decorator raises a {@code TypeError} on the first call, before anything is traced, and the hazard is
	 * independent of any {@code input_signature}: a bare decorator fails the same way. A function factored out of Functional model
	 * construction, taking the symbolic input and returning symbolic outputs, is an ordinary shape, so the decline is the only
	 * behavior-preserving option. See https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/887.
	 */
	HAS_KERAS_SYMBOLIC_ARGUMENTS(23),

	/**
	 * A parameter's direct consumers impose a single eager-effective dtype that differs from the dtype the parameter is fed, and no input
	 * signature will be written to carry that difference. The repair for such a divergence is the pin: the emitted specification names the
	 * imposed dtype, so the boundary cast reproduces what eager execution did per operation. Without a specification there is no boundary
	 * to cast at, and tracing materializes the argument at its fed dtype, so the operation that converted it eagerly raises instead
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/861, Case 1).
	 * <p>
	 * Distinct from {@link #HAS_CONFLICTING_EAGER_DTYPE_COERCIONS} in what is available rather than in the hazard. There the consumers
	 * disagree, so no specification exists that preserves them all and the conversion is refused however inference is configured. Here one
	 * specification would preserve the function exactly, and the conversion is refused only because that specification is not going to be
	 * written: inference is off, or it is on and the specification is absent for an unrelated reason. The same function converts safely the
	 * moment a specification carrying the pin can be emitted.
	 */
	HAS_UNWRITABLE_EAGER_DTYPE_PIN(24),

	/**
	 * The function returns a {@code tf.Operation}. TensorFlow accepts only Tensors, ExtensionTypes, or {@code None} as the return of a
	 * traced function, so the decorator raises whatever specification accompanies it. Unlike the withheld-signature cases, there is no
	 * decoration of such a function that works, so the conversion is declined rather than the specification withheld.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/929">Issue 929</a>
	 */
	RETURNS_OPERATION(25),

	/**
	 * The function's supplied {@code input_signature} disagrees with its reachable call sites: it is strictly tighter than the inferred
	 * signature, or incomparable with it, or it declares fewer parameters than they pass. Since the inferred signature is the join over the
	 * evidence at those call sites, that evidence contradicts the supplied one: such a call raises at runtime (a shape mismatch, a tensor
	 * of the wrong dtype, or an undeclared argument), TensorFlow silently casts it to the declared dtype (a NumPy array), or, for a Python
	 * value, either happens depending on the direction of the conversion. Rewriting the signature to admit the call would repair the
	 * program rather than refactor it, so the signature is left unchanged and the disagreement is reported.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/808">Issue 808</a>
	 */
	SUPPLIED_INPUT_SIGNATURE_DISAGREES_WITH_CALLS(26),

	/**
	 * The function's supplied {@code input_signature} is broader than its reachable call sites require, but narrowing it to the inferred
	 * signature would change a shape the function reads statically at trace time. A statically read axis that the supplied signature leaves
	 * unknown and the inferred one fixes changes the program the function traces, so the narrowing is not behavior-preserving and the
	 * supplied signature is left unchanged.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/808">Issue 808</a>
	 */
	NARROWING_CHANGES_STATICALLY_READ_SHAPE(27),

	/**
	 * The function's supplied {@code input_signature} is broader than its reachable call sites require, but it is given by name rather than
	 * as a literal. The name's binding may be shared with other decorators, and rewriting it for one function would change the others;
	 * rewriting only this decorator's reference would split a signature the developer chose to share. The supplied signature is left
	 * unchanged.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/808">Issue 808</a>
	 */
	SUPPLIED_INPUT_SIGNATURE_SHARED_BY_NAME(28),

	/**
	 * The function's supplied {@code input_signature} is broader than its reachable call sites require, but the function is part of an
	 * interface the program exports, or whether it is could not be determined. The exports recognized are a SavedModel written by
	 * {@code tf.saved_model.save} or {@code tf.keras.models.save_model} (as a {@code signatures} value or dictionary entry, directly or
	 * through {@code get_concrete_function}, or as a function stored on the saved object or an object it holds, such as a method or an
	 * attribute), and a TensorFlow Lite model converted by {@code from_concrete_functions} or {@code from_keras_model}. A {@code save} call
	 * on any other object may be a model saving itself, so the functions stored on it are possibly exported. The exported interface fixes
	 * the signature for its consumers as well as for the reachable callers, so narrowing it could reject inputs the exported model is meant
	 * to accept. This is a stated relaxation of the closed-world assumption, taken only for true exports: a {@code get_concrete_function}
	 * call that only forces a trace does not count. The supplied signature is left unchanged.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/808">Issue 808</a>
	 */
	SUPPLIED_INPUT_SIGNATURE_EXPORTED(29),

	/**
	 * The function's supplied {@code input_signature} is broader than its reachable call sites require, but its literal carries text the
	 * narrowed signature would drop: a spec argument other than the shape and dtype (most often a {@code name}, which changes the traced
	 * placeholders and the function's structured input signature), a comment, or a string. The supplied signature is left unchanged.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/808">Issue 808</a>
	 */
	NARROWING_WOULD_DROP_SPEC_TEXT(30),

	/**
	 * A hybrid function that a hybrid-to-eager rule (no tensor parameter, a primitive parameter, or no tensor computation) would otherwise
	 * de-hybridize carries a supplied {@code input_signature}, so it is kept hybrid. Each rule has its own reason. Under no tensor
	 * parameter (P2), the body receives tensors, and removing the decorator changes how the arguments are converted and validated. Under a
	 * primitive parameter (P3), the signature means a primitive argument does not cause retracing. Under no tensor computation (P6),
	 * removing the decorator deletes the validation and conversion of the arguments. The function selects no transformation.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/997">Issue 997</a>
	 */
	HAS_SUPPLIED_INPUT_SIGNATURE(31),

	/**
	 * The function is a method whose first argument is bound (an instance method or a {@code classmethod}) and is decorated with
	 * {@code tf.custom_gradient}. Under {@code tf.function}, {@code custom_gradient} runs in graph mode and converts every argument to a
	 * tensor, the bound {@code self} or {@code cls} included, which raises; with {@code tf.function} beneath {@code custom_gradient}
	 * instead, the gradient function's return is rejected. No decorator order works, so the conversion is declined. A {@code staticmethod}
	 * and a plain function have no bound argument and are hybridized above {@code tf.custom_gradient} (#996).
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1000">Issue 1000</a>
	 */
	IS_BOUND_CUSTOM_GRADIENT_METHOD(32),

	/**
	 * The function is hybrid and has an inferred input signature that would be added to its decorator, but the names the signature is
	 * written with, {@code TensorSpec} or a dtype constant, aren't in scope under the file's import shape, as with
	 * {@code from tensorflow import function} alone. Writing it would raise {@code NameError}, so the signature is withheld and the
	 * decorator is not reconfigured. A file with no TensorFlow import of its own, such as one reaching {@code tf} by a star import, gets an
	 * injected import instead and is reconfigured.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1018">Issue 1018</a>
	 */
	INFERRED_INPUT_SIGNATURE_NAMES_NOT_IMPORTED(33),

	/**
	 * A call to the eager function sits inside a guard that dispatches on the exception it raises, and adding {@code tf.function} may
	 * change that exception, so the guard would treat it differently. A guard is an {@code assertRaises} or {@code pytest.raises} block or
	 * a {@code try} statement's body. A {@code tf.errors} class is what a kernel raises as it runs, but a bare decorator traces the
	 * function with the argument's own shape and dtype, and an operation whose static check fails on them raises at trace time instead:
	 * {@code tf.matmul} of a rank-1 tensor raises {@code InvalidArgumentError} eagerly and {@code ValueError} under {@code tf.function},
	 * and an operation on a tensor of the wrong dtype {@code TypeError} (TensorFlow 2.9.3). A data-dependent error, such as an out-of-range
	 * {@code tf.gather} or a failed {@code tf.debugging.assert_positive}, is still raised by the kernel and survives the decorator.
	 * <p>
	 * The two kinds cannot be told apart from the body, so the conversion is refused where the guarded call's argument for a tensor
	 * parameter has a shape or dtype that no call outside every guard passes, or one that is not fully known, such as a container or a
	 * {@code None}, and a guard around the call distinguishes the kernel's error from what tracing would raise. An argument of a type an
	 * unguarded call passes traced without a static error, so its failure is data-dependent and the function converts. A failed static
	 * check is raised eagerly as {@code InvalidArgumentError} in every case measured, so a guard is read for whether it admits that class
	 * (or its ancestor {@code OpError}); another {@code tf.errors} class, such as the {@code OutOfRangeError} that ends a dataset loop, is
	 * raised where tracing raises it too. An {@code assertRaises} or {@code pytest.raises} block declares that the call raises what it
	 * admits, so it distinguishes when it admits {@code InvalidArgumentError} but not what tracing raises; one admitting neither declares
	 * an exception that tracing raises where the body does. A {@code try} statement declares nothing about whether the call raises, so its
	 * {@code except} clauses distinguish in either direction: when the first clause to catch what tracing raises is not the first to catch
	 * {@code InvalidArgumentError}, as with {@code except tf.errors.InvalidArgumentError} or {@code except ValueError} alone. A guard
	 * admits an exception by naming that class, {@code Exception}, or {@code BaseException}, and a bare {@code except} admits every
	 * exception.
	 * <p>
	 * A {@code try} statement in the function's own body, around a call into TensorFlow or the program's own code, is a hazard of its own,
	 * since converting the function makes that body a trace. The operation then no longer runs inside the statement: a kernel's error,
	 * data-dependent or not, is raised when the graph runs, outside it, so any clause that may catch a kernel's error is bypassed, whether
	 * it names a {@code tf.errors} class, {@code Exception}, or {@code BaseException}, is a bare {@code except}, or cannot be read. A
	 * clause catching {@code ValueError} or {@code TypeError} but no kernel's error distinguishes as well, since a failed static check now
	 * reaches it. No call outside the statement shows what the call is passed, so the clauses alone decide. Unlike
	 * {@link InferenceResult.AbsenceReason#WITHHELD_DECLARED_FAILURE_EXCEPTION}, where only the signature changes the exception and is
	 * withheld, here the bare decorator changes it, so there is no decoration that preserves the dispatch, and the refusal holds with
	 * input-signature inference on or off.
	 * <p>
	 * Only guards written around the call itself are seen: an exception handled by a {@code try} statement in a caller further up the stack
	 * is not, and neither is a call made by {@code unittest} on the program's behalf, as in {@code assertRaises(E, f, x)}, which the call
	 * graph does not model.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1014">Issue 1014</a>
	 */
	TRACING_CHANGES_GUARDED_EXCEPTION(34),

	/**
	 * The function's body (transitively) applies Python to a tensor in a way tracing cannot carry, so hybridization raises where the eager
	 * function runs: {@code bool} of a tensor, which tracing cannot evaluate on a symbolic tensor, or a branch on a tensor where the paths
	 * disagree about {@code None} (a {@code return None} beside a returned tensor, or a variable left {@code None} on one path), which
	 * AutoGraph's conversion of the branch to {@code tf.cond} rejects. A value is a tensor when the tensor-type analysis types it, so a
	 * Python {@code bool}, such as an {@code is None} test's, is decided while tracing and left alone. A branch on a tensor whose paths
	 * agree is converted by AutoGraph and is left alone, and so are {@code int} and {@code float}, which AutoGraph converts to casts. A
	 * {@code None} return under a nested condition that is constant at trace time is still counted, which costs a refusal.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1074">Issue 1074</a>
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1083">Issue 1083</a>
	 */
	HAS_UNTRACEABLE_PYTHON_ON_PARAMETERS(35),

	/**
	 * A value crossing the function's {@code tf.function} boundary does not cross it unchanged. A returned {@code tf.Variable}, at the top
	 * level or inside a returned list, tuple, or dictionary, is converted to a tensor holding its value, and a returned
	 * {@code tf.TensorArray} to a tensor. The conversion raises nothing, but the eager object's identity and mutability are lost: a caller
	 * that assigns to the variable, compares its reference, or writes to the array fails or means something else. A {@code tf.TensorSpec}
	 * passed as an argument, also inside a list, tuple, or dictionary, makes the call itself raise a {@code ValueError}, and a Python
	 * {@code set} passed the same way makes it raise a {@code TypeError}, whatever the set holds, since {@code tf.function} can't build a
	 * trace key for it. Only a set display or comprehension is seen, since a set built by calling {@code set} has no allocation yet. A
	 * variable used inside the body, or a tensor array stacked before it is returned, crosses nothing and is left alone.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1075">Issue 1075</a>
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1184">Issue 1184</a>
	 * @see <a href="https://github.com/wala/ML/issues/1202">wala/ML#1202</a>
	 */
	HAS_UNCROSSABLE_BOUNDARY_VALUES(36),

	/**
	 * The function's body stores into a parameter-derived, tensor-typed value by subscript ({@code y[i] = v}, augmented forms included).
	 * Eagerly the value can be a NumPy array, which supports the store; under {@code tf.function} tracing it is a symbolic tensor, which
	 * has no item assignment, so tracing raises a {@code TypeError}. A store into a Python collection, even one of tensors, does not fire.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1098">Issue 1098</a>
	 */
	HAS_TENSOR_PARAMETER_ITEM_ASSIGNMENT(37),

	/**
	 * The function's body, or code it calls, reads a field of an object whose value the tensor-type analysis types as a tensor, or whose
	 * value may be a Python scalar ({@code int}, {@code float}, {@code bool} or {@code str}), and another function rebinds that field, as
	 * the same object and field per the pointer analysis, outside the methods that set the object up once: the {@code __init__} of its
	 * class or a base, and the {@code build} of a Keras {@code Layer} or {@code Model} subclass, resolved through the engine's class
	 * hierarchy, invoked on the object itself. Eagerly every call reads the field's current value; under {@code tf.function} the first
	 * trace captures the value the field held then, and later calls reuse it after the field is rebound, so the converted function returns
	 * the first call's state. A field set only there, and a {@code tf.Variable} updated in place with {@code assign}, are read live and
	 * left alone. A rebound Python scalar is read stale the same way. Its read counts since
	 * https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1048, under which a primitive field of an object keyed by its
	 * identity no longer makes a primitive parameter, since it never causes a retrace. A field only ever holding one constant, such as a
	 * class-body constant, is read live, since a scalar read counts only when its field may hold more than one value. The elements of a
	 * list, tuple, dictionary, or set aren't covered, though, which {@code tf.function} passes in afresh when the container is an argument.
	 * Objects are told apart by allocation site, so a getter of an object created afresh on each call is refused although no instance it
	 * reads is rebound between two of its reads, unless each write to the object is part of its construction.
	 * <p>
	 * A write is part of an object's construction when the function making it has just created the object, or when it is made by a method
	 * called only on an object its caller has just created, and nothing that may run the reading function is called between the creation
	 * and the write (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1165). Such a write doesn't fail this
	 * precondition, since each object's field then holds one value from the reading function's first run on it. A write to an object whose
	 * class declares a special method other than {@code __init__} and {@code __call__}, or a property's setter or deleter, still fails it:
	 * Python runs such a member with no call in the program, so what runs between the creation and the write isn't known. The rule rests on
	 * the call graph holding every caller: a caller outside it that writes the field again after a read, such as a client of a library,
	 * leaves a converted function returning the value it was traced with, without an error.
	 * <p>
	 * Nor does a write to a field of a module that the module's own body makes, binding a name at its top level, when nothing that may run
	 * before it runs the reading function: neither a call the body makes nor the body of a module it imports
	 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1365). Python runs a module's body once, as the module is first
	 * imported, so a constant that a module binds holds its last binding from the reading function's first run on. A write to the field
	 * from anywhere else still fails it. A function reading a variable of its own script reads no field, so a script that binds the
	 * variable again between two calls of the function is missed.
	 * <p>
	 * The guide documents this: a trace is keyed on the arguments, so changing a Python global or free variable, a field of {@code self}
	 * among them, does not retrace, and the value read when the function was traced persists.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1076">Issue 1076</a>
	 * @see <a href="https://www.tensorflow.org/guide/function#rules_of_tracing">Better performance with tf.function: Rules of tracing</a>
	 * @see <a href="https://www.tensorflow.org/guide/function#changing_python_global_and_free_variables">Better performance with
	 *      tf.function: Changing Python global and free variables</a>
	 */
	HAS_REBOUND_STATE_READS(39),

	/**
	 * The function may return a Python primitive: an {@code int}, {@code float}, {@code str}, or {@code bool} constant, at the top level or
	 * inside a returned list, tuple, or dictionary. {@code tf.function} converts every returned Python value other than {@code None} to a
	 * tensor, so the caller receives a tensor where it received a Python value, whatever it then does with it. A caller that hashes the
	 * value, tests its type, or passes it to an API that needs a Python value, such as a layer's constructor called while Keras builds a
	 * model, fails. A returned {@code bool} is converted too, so it counts. A returned {@code None}, and a value a TensorFlow operation
	 * computes, such as {@code tf.size(x)}, cross unchanged and are left alone, and so is a function whose every call discards its result.
	 * The check reads the constants in the returned values' points-to sets, so it covers literal Python constants, including straight-line
	 * constant arithmetic over names bound once in the file, which the front end folds. A scalar computed at run time, such as
	 * {@code len(xs)} or a product of it, has no abstract value and is not yet seen (https://github.com/wala/ML/issues/805).
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1117">Issue 1117</a>
	 */
	RETURNS_PYTHON_PRIMITIVE(40),

	/**
	 * A shape known only as a tensor value crosses the function's boundary: a parameter's value gives the static dimensions of an op's
	 * result that the function returns, such as the shape operand of {@code tf.reshape}, or the function returns a value derived from a
	 * dynamic shape op, such as {@code tf.shape(x)[1:]}. Inside one graph, shape inference partially evaluates such a shape tensor back to
	 * static extents; across a {@code tf.function} call only the tensor's type crosses, not its value, so the dimensions become
	 * {@code None}, and a caller that reads them statically, such as a Keras layer's lazy {@code build}, raises. Converting either side of
	 * the boundary breaks the caller, with a bare decorator or an inferred signature alike. The check refuses on either direction without
	 * proving that a static read exists downstream, a conservative over-refusal. See {@link ShapeValueBoundaryAnalysis}.
	 */
	PASSES_SHAPE_VALUE_ACROSS_BOUNDARY(41),

	/**
	 * The function's body passes a parameter-derived, tensor-typed value as {@code tf.constant}'s {@code value}. Eagerly the value is a
	 * NumPy array or an eager tensor, which {@code tf.constant} accepts; under {@code tf.function} tracing it is a symbolic tensor, which
	 * {@code tf.constant} rejects, so tracing raises a {@code TypeError} whatever the caller passes. A Python collection does not fire.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1169">Issue 1169</a>
	 */
	HAS_TENSOR_PARAMETER_CONSTANT(42),

	/**
	 * A call site passes a parameter a NumPy array, and the body combines an element of it, read by a subscript, with a value of another
	 * dtype at an operation that converts its operands, such as a comparison or an arithmetic operator. Eagerly the element is a NumPy
	 * scalar, which the operation converts to the other operand's dtype; under {@code tf.function} the array crosses the boundary as a
	 * tensor of its own dtype, and the operation rejects the element with a {@code TypeError}. No input signature repairs this, since one
	 * casting the array to the imposed dtype changes every other read of it. Whether the argument is an array is Ariadne's fact, the NumPy
	 * producing-library origin of the value the call site passes, so an element of a tensor's {@code numpy()} result counts. An element
	 * read by unpacking, such as {@code h, w = shape}, is not this check's: unpacking the argument iterates it, which
	 * {@link #HAS_TENSOR_PARAMETER_ITERATION} refuses (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1292).
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1111">Issue 1111</a>
	 */
	HAS_NUMPY_ELEMENT_DTYPE_COERCIONS(43),

	/**
	 * The function, or code it calls, calls {@code tf.reshape} with a shape operand that may be rank 0, such as {@code tf.reshape(t, -1)}.
	 * Eagerly, TensorFlow's {@code Reshape} kernel accepts a scalar shape; in a graph, its shape inference requires a rank-1 shape operand,
	 * so the converted function raises {@code ValueError: Shape must be rank 1 but is rank 0} on its first trace. The engine gives the
	 * operand's rank, and only an operand that may be rank 0 refuses, so one that is a scalar on some path and a vector on another is
	 * refused too. An operand of unknown rank, such as one behind a starred argument, is not refused. See
	 * {@link ScalarShapeReshapeAnalysis}.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1170">Issue 1170</a>
	 */
	RESHAPES_WITH_SCALAR_SHAPE(44),

	/**
	 * The hybrid function, or code it calls, calls an API that works only while a graph is being built, such as {@code tf.gradients} or an
	 * optimizer's {@code get_gradients}. Removing the decorator runs the call eagerly, where it raises or returns {@code None} gradients,
	 * so the function is kept hybrid. The engine names the APIs a call invokes; which of them are graph-only is HFR's policy. This is the
	 * hybrid-to-eager counterpart of {@link #HAS_EAGER_ONLY_CALLS}. See {@link GraphOnlyCallAnalysis}.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1171">Issue 1171</a>
	 */
	HAS_GRAPH_ONLY_CALLS(45),

	/**
	 * The function, or code it calls, may create a Keras layer's variables, as a layer's first call does when it builds the layer, in a
	 * shape that changes its behavior under {@code tf.function} ({@link LayerBuildShape}). The engine names the variable creation of a
	 * program layer's {@code build} and of a built-in layer's first call alike. Calling, on every call, sublayers constructed in
	 * {@code __init__} or {@code build} is safe: Keras builds them under {@code init_scope} during the first trace, and a retrace builds
	 * nothing. A function is refused only for one of three shapes, which the failure's message names:
	 * <ol>
	 * <li>{@link LayerBuildShape#CONSTRUCTED_IN_BODY}: it, or a function it calls other than a layer's {@code __init__} or {@code build},
	 * constructs a layer that may create variables, so each trace creates new ones, and the second raises. A model always may; a layer
	 * creating none, constructed and only called in the trace, is constructed afresh harmlessly.</li>
	 * <li>{@link LayerBuildShape#FIRST_CALL_ON_RETRACE}: it, or a function it calls, may first call a layer under a branch or loop whose
	 * condition may differ between traces, such as one depending on a parameter, on a field another method rebinds, or on a value whose
	 * source can't be shown. A retrace then creates the layer's variables and raises.</li>
	 * <li>{@link LayerBuildShape#COLLIDING_NAMES}: two sublayers reachable from its receiver may carry the same constant name, or one
	 * carries a computed name. The build runs inside the trace, outside the name scopes of the layers that enclose it, so their variables
	 * may get the same names, such as {@code dense/kernel:0}, and saving the weights by name, such as to HDF5, fails with
	 * {@code ValueError: Unable to synchronously create dataset (name already exists)}. It is refused only when a run reaching it, the code
	 * one script reaches, may save or load weights by name. pytest runs every test, and every script holding one, in one run. A program
	 * method no entry point reaches, such as a Keras callback's, may be in any run. Such a run calls, whether through an attribute or a
	 * name imported into scope, {@code init_from_checkpoint} or {@code Saver}; {@code save}, {@code save_weights} or {@code save_model}
	 * with a {@code save_format} of {@code "h5"}, or one that isn't a constant; {@code load_weights} passing a {@code by_name} that isn't
	 * {@code False}; or any of these, {@code load_model} or {@code ModelCheckpoint} with a path that may name an HDF5 file, one ending in
	 * {@code .h5}, {@code .hdf5} or {@code .keras}, or one that isn't known. A {@code save_weights} with a {@code save_format} of
	 * {@code "tf"} keys nothing by name, and neither does a program that saves a SavedModel or sets weights by position.</li>
	 * </ol>
	 * A Keras model's {@code call} saves regardless, so a method whose receiver the engine knows to be a model is exempt; one whose
	 * receiver is unknown is checked. A function that is no instance method, a {@code staticmethod} or {@code classmethod} helper on a
	 * nested layer included, runs inside no layer's name scope and has no {@code self} receiver, so it is exempt from the third shape and
	 * checked for the first two. See {@link LayerBuildAnalysis}.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1172">Issue 1172</a>
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1224">Issue 1224</a>
	 */
	MAY_BUILD_LAYERS(46),

	/**
	 * A call site receives a NumPy array from the function today: the engine gives the call's result a NumPy-only producing-library origin,
	 * as for a function that slices and subtracts an array it is passed. Under {@code tf.function}, the array crosses the boundary as a
	 * tensor and the result comes back as a tensor, so a caller that uses it as an array, such as by indexing it with an integer array,
	 * raises a {@code TypeError}. The change in the result's type is visible to every such caller, so the conversion is refused whatever
	 * the callers do with it. A call whose result is a tensor eagerly too, because the argument is one or a TensorFlow operation produced
	 * the result, does not refuse.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1199">Issue 1199</a>
	 */
	RETURNS_NUMPY_ARRAY(47),

	/**
	 * The function may return a {@code tf.TensorShape}, at the top level or inside a returned list, tuple, or dictionary. A traced function
	 * returns only tensors. When the shape has an unknown extent, tracing raises a {@code TypeError}. When it is fully defined, the caller
	 * receives a tensor of its extents where it received a shape, so a caller that reads it as one, such as with {@code as_list()}, fails.
	 * Which of the two happens depends on the shape each trace computes, and the first raises whatever the callers do with the result, so
	 * the conversion is refused either way. The check reads the types in the returned values' points-to sets, so it covers the shapes the
	 * engine types: the one of a {@code shape} attribute read on a tensor the engine allocates, and the one a call of
	 * {@code tf.TensorShape} constructs. A shape from a producer the engine does not model, such as {@code get_shape()} or a dataset's
	 * {@code element_spec}, or read from a tensor the engine gives no value, has no abstract value and is not yet seen. The tensor
	 * {@code tf.shape} returns crosses as a tensor and is left alone, and a shape's extents returned as Python integers are
	 * {@link #RETURNS_PYTHON_PRIMITIVE}'s.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1293">Issue 1293</a>
	 */
	RETURNS_TENSOR_SHAPE(48),

	/**
	 * The function is already hybrid and is reached through {@code tf.distribute.Strategy.run}. That call path rewraps the function as a
	 * clone that keeps its decorator's arguments and calls the clone with the arguments and keyword arguments as two values, so a signature
	 * in the decorator binds to those two values instead of the function's own parameters, and the function raises on arity before any
	 * argument is examined. Writing the inferred signature into the decorator, whether added or in place of a supplied one, is the only
	 * change reconfiguration makes, so the function is declined rather than reconfigured. A function that is not yet hybrid is converted
	 * with a bare decorator instead, its signature withheld as {@link InferenceResult.AbsenceReason#WITHHELD_REPLICA_INVOKED}.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/928">Issue 928</a>
	 */
	IS_REPLICA_INVOKED(49),

	/**
	 * The function's body appends to, or extends, a Python list in a {@code for} loop that AutoGraph stages as a {@code tf.while_loop}, one
	 * over a {@code tf.range} or over a tensor, and reads the list after the loop. Eagerly the loop runs in Python, and the list holds an
	 * element per iteration. Under {@code tf.function}, the loop's body is traced once, in the loop's own graph, so the list holds one
	 * tensor of that graph: an operation such as {@code tf.stack} given the list raises an {@code InaccessibleTensorError}, and a read such
	 * as {@code len} sees one element. A loop over a Python {@code range}, a Python collection or a NumPy array is unrolled during tracing,
	 * a list only read inside the loop stays in the loop's graph, and a list the loop makes afresh on each iteration is carried as a loop
	 * variable, so none of these is refused. The list is followed through its own variable, so a read through another variable bound to it,
	 * or through a container holding it, is not seen, and nor is an append in a function the loop calls.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1350">Issue 1350</a>
	 */
	READS_LIST_APPENDED_IN_TENSOR_LOOP(50),

	/**
	 * The hybrid function is exported as a SavedModel serving signature: it, or the concrete function it gives through
	 * {@code get_concrete_function}, is passed as the {@code signatures} of {@code tf.saved_model.save}, of
	 * {@code tf.keras.models.save_model}, or of a {@code save} call on another object, directly or as an entry of a mapping or other
	 * container written there. TensorFlow builds a signature only from a {@code tf.function}, so removing the decorator makes the save
	 * raise a {@code ValueError}, or the {@code get_concrete_function} call an {@code AttributeError}, whatever its callers pass. The
	 * function is kept hybrid, whichever hybrid-to-eager rule would have de-hybridized it. The value is followed as {@link ExportAnalysis}
	 * follows it: the engine gives a {@code get_concrete_function} result no value, so a concrete function is traced back to its function
	 * only where the save call's node computes it, as the argument itself or as an entry of a container literal written there. A function
	 * stored on an object saved whole is part of the exported object rather than a signature, and is not refused for it.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1352">Issue 1352</a>
	 * @see <a href="https://github.com/wala/ML/issues/1433">wala/ML issue 1433</a>
	 */
	IS_SAVED_MODEL_SIGNATURE(51),

	/**
	 * The function's decorator may be {@code tf.function} or something else, by which of its name's bindings runs: a name the program binds
	 * to {@code tf.function} on one path and to another function on another, as a module does that binds {@code function} to
	 * {@code tf.function} under TensorFlow 2 and to a function warning that it's disabled under TensorFlow 1. The function is hybrid where
	 * the decorator is {@code tf.function}, so converting it to hybrid would stack a second {@code tf.function} there. Removing or
	 * reconfiguring the decorator would change what it does where it is something else, or pass that function arguments it may not take. No
	 * refactoring is offered.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1364">Issue 1364</a>
	 */
	IS_CONDITIONALLY_HYBRID(52),

	/**
	 * The eager function's decorator may be {@code tf.function}: its name is bound by an assignment that can't be followed to what it
	 * binds, and by no binding found to be {@code tf.function}. Such an assignment binds a value other than a name, such as
	 * {@code functools.partial(tf.function, jit_compile=True)} or another call's result, unpacks, lies past the chain of assignments
	 * followed, or binds a name whose own lookup fails. Converting the function to hybrid would stack a second {@code tf.function} where
	 * the decorator is one, so it isn't offered. A decorator with no definition at all keeps the function eager, as before, since nothing
	 * shows that it is an alias.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1364">Issue 1364</a>
	 */
	HAS_UNDETERMINABLE_DECORATOR(53),

	/**
	 * P3 failure: the hybrid function has a primitive parameter, but no two distinct values of it are known, so its decorator, which may be
	 * keeping it from retracing, is kept.
	 *
	 * @see <a href="https://github.com/ponder-lab/Hybridize-Functions-Refactoring/pull/1392">Pull request 1392</a>
	 */
	PRIMITIVE_PARAMETER_NOT_ESTABLISHED_TO_VARY(54);

	static {
		// check that the codes are unique.
		assert Arrays.stream(PreconditionFailure.values()).map(PreconditionFailure::getCode).distinct()
				.count() == PreconditionFailure.values().length : "Codes must be unique.";
	}

	public static void main(String[] args) {
		System.out.println("code,name");
		for (PreconditionFailure failure : PreconditionFailure.values())
			System.out.println(failure.getCode() + "," + failure);
	}

	private int code;

	private PreconditionFailure(int code) {
		this.code = code;
	}

	public int getCode() {
		return this.code;
	}
}
