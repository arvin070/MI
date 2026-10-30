#import "MIEngineBridge.h"
#import <Python/Python.h>
@import OnnxRuntimeBindings;

@interface MIEngineBridge ()
@property(nonatomic, strong) ORTEnv *environment;
@property(nonatomic, strong) ORTSession *session;
@property(nonatomic, strong) NSMutableData *input;
@property(nonatomic, strong) ORTValue *tensor;
@property(nonatomic, assign) PyObject *runtime;
@end
static __weak MIEngineBridge *inferenceOwner;

static NSError *BridgeError(NSString *message) {
    return [NSError errorWithDomain:@"MI.EmbeddedEngine" code:1
                          userInfo:@{NSLocalizedDescriptionKey: message ?: @"Embedded engine failed"}];
}
static NSString *PythonError(void) {
    PyObject *type = NULL, *value = NULL, *trace = NULL;
    PyErr_Fetch(&type, &value, &trace);
    PyErr_NormalizeException(&type, &value, &trace);
    PyObject *str = value ? PyObject_Str(value) : NULL;
    const char *utf8 = str ? PyUnicode_AsUTF8(str) : NULL;
    NSString *message = utf8 ? [NSString stringWithUTF8String:utf8] : @"Python call failed";
    Py_XDECREF(str); Py_XDECREF(type); Py_XDECREF(value); Py_XDECREF(trace);
    return message;
}
static PyObject *Infer(PyObject *module, PyObject *values) {
    MIEngineBridge *owner = inferenceOwner;
    if (!owner) { PyErr_SetString(PyExc_RuntimeError, "Native inference session unavailable"); return NULL; }
    PyObject *seq = PySequence_Fast(values, "Expected float32 G2 input sequence");
    if (!seq) return NULL;
    if (PySequence_Fast_GET_SIZE(seq) != 450) {
        Py_DECREF(seq); PyErr_SetString(PyExc_ValueError, "Expected tensor [1,15,30]"); return NULL;
    }
    float *input = owner.input.mutableBytes;
    for (int i = 0; i < 450; i++) {
        input[i] = (float)PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, i));
        if (PyErr_Occurred()) { Py_DECREF(seq); return NULL; }
    }
    Py_DECREF(seq);
    NSError *error = nil;
    NSDictionary<NSString *, ORTValue *> *out = [owner.session runWithInputs:@{@"imu_window": owner.tensor}
        outputNames:[NSSet setWithArray:@[@"speed_mps", @"speed_sigma"]] runOptions:nil error:&error];
    NSData *speed = [out[@"speed_mps"] tensorDataWithError:&error];
    NSData *sigma = [out[@"speed_sigma"] tensorDataWithError:&error];
    if (!out || error || speed.length != sizeof(float) || sigma.length != sizeof(float)) {
        PyErr_SetString(PyExc_RuntimeError, error.localizedDescription.UTF8String ?: "Invalid ONNX output"); return NULL;
    }
    float v, s; memcpy(&v, speed.bytes, sizeof(v)); memcpy(&s, sigma.bytes, sizeof(s));
    return Py_BuildValue("(dd)", (double)v, (double)s);
}
static PyMethodDef Methods[] = {{"infer", Infer, METH_O, "Execute the local frozen G2 model."}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef Module = {PyModuleDef_HEAD_INIT, "_mi_native", NULL, -1, Methods};
static PyObject *PyInit_mi_native(void) { return PyModule_Create(&Module); }

@implementation MIEngineBridge
- (BOOL)open:(NSString *)resources storage:(NSString *)storage error:(NSError **)error {
    if (self.runtime) return YES;
    NSError *nativeError = nil;
    self.environment = [[ORTEnv alloc] initWithLoggingLevel:ORTLoggingLevelWarning error:&nativeError];
    ORTSessionOptions *options = [[ORTSessionOptions alloc] initWithError:&nativeError];
    if (!self.environment || !options || ![options setIntraOpNumThreads:1 error:&nativeError]) {
        if (error) *error = nativeError ?: BridgeError(@"Cannot initialize ONNX Runtime"); return NO;
    }
    NSString *model = [resources stringByAppendingPathComponent:@"runtime/model.onnx"];
    self.session = [[ORTSession alloc] initWithEnv:self.environment modelPath:model sessionOptions:options error:&nativeError];
    self.input = [NSMutableData dataWithLength:450 * sizeof(float)];
    self.tensor = [[ORTValue alloc] initWithTensorData:self.input elementType:ORTTensorElementDataTypeFloat
        shape:@[@1, @15, @30] error:&nativeError];
    if (!self.session || !self.tensor || nativeError) { if (error) *error = nativeError ?: BridgeError(@"Model unavailable"); return NO; }
    inferenceOwner = self;
    if (!Py_IsInitialized()) {
        PyImport_AppendInittab("_mi_native", PyInit_mi_native);
        PyPreConfig pre; PyPreConfig_InitIsolatedConfig(&pre); pre.utf8_mode = 1;
        PyStatus status = Py_PreInitialize(&pre);
        if (PyStatus_Exception(status)) { if (error) *error = BridgeError(@"CPython pre-initialization failed"); return NO; }
        PyConfig config; PyConfig_InitIsolatedConfig(&config);
        config.write_bytecode = 0; config.buffered_stdio = 0;
        config.install_signal_handlers = 0; config.module_search_paths_set = 1;
        NSString *home = [NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:@"python"];
        status = PyConfig_SetBytesString(&config, &config.home, home.UTF8String);
        NSArray *paths = @[[home stringByAppendingPathComponent:@"lib/python3.13"],
                           [home stringByAppendingPathComponent:@"lib/python3.13/lib-dynload"],
                           [NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:@"site-packages"],
                           [resources stringByAppendingPathComponent:@"app"]];
        for (NSString *path in paths) {
            wchar_t *wide = Py_DecodeLocale(path.UTF8String, NULL);
            if (!wide) { PyConfig_Clear(&config); if (error) *error = BridgeError(@"Invalid Python path"); return NO; }
            status = PyWideStringList_Append(&config.module_search_paths, wide); PyMem_RawFree(wide);
            if (PyStatus_Exception(status)) break;
        }
        if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
        NSString *failure = PyStatus_Exception(status) ? [NSString stringWithUTF8String:status.err_msg ?: "Python initialization failed"] : nil;
        PyConfig_Clear(&config);
        if (failure) { if (error) *error = BridgeError(failure); return NO; }
        PyEval_SaveThread();
    }
    PyGILState_STATE gil = PyGILState_Ensure();
    PyObject *module = PyImport_ImportModule("mi_ios_runtime");
    PyObject *factory = module ? PyObject_GetAttrString(module, "IOSRuntime") : NULL;
    self.runtime = factory ? PyObject_CallFunction(factory, "ss", resources.UTF8String, storage.UTF8String) : NULL;
    BOOL ok = self.runtime != NULL;
    if (!ok && error) *error = BridgeError(PythonError());
    Py_XDECREF(factory); Py_XDECREF(module); PyGILState_Release(gil);
    return ok;
}
- (NSString *)execute:(NSString *)request error:(NSError **)error {
    if (!self.runtime) { if (error) *error = BridgeError(@"Engine has not started"); return nil; }
    PyGILState_STATE gil = PyGILState_Ensure();
    PyObject *response = PyObject_CallMethod(self.runtime, "execute", "s", request.UTF8String);
    NSString *result = nil;
    if (response) {
        const char *text = PyUnicode_AsUTF8(response);
        if (text) result = [NSString stringWithUTF8String:text];
    }
    if (!result && error) *error = BridgeError(PythonError());
    Py_XDECREF(response); PyGILState_Release(gil);
    return result;
}
- (void)dealloc {
    if (_runtime && Py_IsInitialized()) {
        PyGILState_STATE gil = PyGILState_Ensure(); Py_DECREF(_runtime); PyGILState_Release(gil);
    }
    // Keep the interpreter process-wide: NumPy cannot safely be finalized and
    // reinitialized between trips. Runtime/trip/model objects are released.
}
@end
