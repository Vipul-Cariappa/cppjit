// Bindings
#include "cppjit_interop.h"
#include "cpyrt.h"

using namespace cppjit;
#include "CPPInstance.h"
#include "MemoryRegulator.h"

// Standard
#include <assert.h>

// Memory regulation hooks
cpyrt::MemHook_t cpyrt::MemoryRegulator::registerHook = nullptr;
cpyrt::MemHook_t cpyrt::MemoryRegulator::unregisterHook = nullptr;

//- public members -----------------------------------------------------------
//-----------------------------------------------------------------------------
bool cpyrt::MemoryRegulator::RegisterPyObject(CPPInstance* pyobj,
                                              interop::TCppObject_t cppobj) {
  // start tracking <cppobj> proxied by <pyobj>
  if (!(pyobj && cppobj))
    return false;

  if (registerHook) {
    auto res = registerHook(cppobj, pyobj->ObjectIsA(false));
    if (!res.second)
      return res.first;
  }

  CppToPyMap_t* cppobjs = ((CPPClass*)Py_TYPE(pyobj))->fImp.fCppObjects;
  if (!cppobjs)
    return false;

  // if an address was already associated with a different object, then stop
  // following the old and force insert the new proxy for following
  const auto& res = cppobjs->insert(std::make_pair(cppobj, (PyObject*)pyobj));
  if (!res.second) {
    ((CPPInstance*)res.first->second)->fFlags &= ~CPPInstance::kIsRegulated;
    (*cppobjs)[cppobj] = (PyObject*)pyobj;
  }

  pyobj->fFlags |= CPPInstance::kIsRegulated;
  return true;
}

//-----------------------------------------------------------------------------
bool cpyrt::MemoryRegulator::UnregisterPyObject(CPPInstance* pyobj,
                                                PyObject* pyclass) {
  // called when the proxy is garbage collected or is about delete the C++
  // instance
  if (!(pyobj && pyclass))
    return false;

  interop::TCppObject_t cppobj =
      pyobj->IsSmart() ? pyobj->GetObjectRaw() : pyobj->GetObject();
  if (!cppobj)
    return false;

  if (unregisterHook) {
    auto res = unregisterHook(cppobj, ((CPPClass*)pyclass)->fCppType);
    if (!res.second)
      return res.first;
  }

  CppToPyMap_t* cppobjs = ((CPPClass*)pyclass)->fImp.fCppObjects;
  if (!cppobjs)
    return false;

  // erase if tracked
  if (cppobjs->erase(cppobj)) {
    pyobj->fFlags &= ~CPPInstance::kIsRegulated;
    return true;
  }

  return false;
}

//-----------------------------------------------------------------------------
PyObject* cpyrt::MemoryRegulator::RetrievePyObject(interop::TCppObject_t cppobj,
                                                   PyObject* pyclass) {
  // lookup to see if a C++ address is already known, return old proxy if
  // tracked
  if (!(cppobj && pyclass))
    return nullptr;

  CppToPyMap_t* cppobjs = ((CPPClass*)pyclass)->fImp.fCppObjects;
  if (!cppobjs)
    return nullptr;

  CppToPyMap_t::iterator ppo = cppobjs->find(cppobj);
  if (ppo != cppobjs->end()) {
    Py_INCREF(ppo->second);
    return ppo->second;
  }

  return nullptr;
}

//-----------------------------------------------------------------------------
void cpyrt::MemoryRegulator::SetRegisterHook(MemHook_t h) {
  // Set custom register hook; called when a regulated object is to be tracked
  registerHook = h;
}

//-----------------------------------------------------------------------------
void cpyrt::MemoryRegulator::SetUnregisterHook(MemHook_t h) {
  // Set custom unregister hook; called when a regulated object is to be
  // untracked
  unregisterHook = h;
}
