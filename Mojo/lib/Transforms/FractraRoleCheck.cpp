// FRACTRA BEGIN: role check pass (new file)
//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/ToolCommon/KGENPasses.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringSwitch.h"
#include <algorithm>
#include <optional>

using namespace M;
using namespace KGEN;

namespace M::KGEN {
#define GEN_PASS_DEF_FRACTRAROLECHECK
#include "Mojo/KGENPasses.h.inc"
} // namespace M::KGEN

namespace {

enum RoleBit : unsigned { kTask = 1, kSubtask = 2, kMinitask = 4 };

static unsigned roleBit(StringRef role) {
  return llvm::StringSwitch<unsigned>(role)
      .Case("task", kTask)
      .Case("subtask", kSubtask)
      .Case("minitask", kMinitask)
      .Default(0);
}

static StringRef roleName(unsigned bit) {
  return bit == kTask ? "task" : bit == kSubtask ? "subtask" : "minitask";
}

/// A runtime primitive and the roles it may run in.
struct Primitive {
  StringRef name;
  unsigned allowed;
};

/// The m2ndp runtime's launch and sync entry points (src/m2ndp.mojo): calls to
/// them on the host build, custom instructions on the device build.
static std::optional<Primitive> classify(Operation *op) {
  if (auto call = dyn_cast<POP::ExternalCallOp>(op)) {
    StringRef f = call.getCallee().getValue();
    if (f == "__m2ndp_start_unit_main")
      return Primitive{"launch_subtask", kTask};
    if (f == "__m2ndp_launch_parallel_local" ||
        f == "__m2ndp_launch_parallel_local_sync" ||
        f == "__m2ndp_launch_prep" || f == "__m2ndp_launch_desc")
      return Primitive{"launch_minitask", kSubtask};
    if (f == "__m2ndp_sync")
      return Primitive{"sync()", kTask | kSubtask};
    return std::nullopt;
  }
  if (isa<POP::InlineAsmOp>(op)) {
    auto assembly = op->getAttrOfType<StringAttr>("assembly");
    if (!assembly)
      return std::nullopt;
    StringRef a = assembly.getValue().ltrim();
    if (a.starts_with(".insn r4 0x5B, 1,")) // m2ndp.launch (launch_desc)
      return Primitive{"launch_minitask", kSubtask};
    if (a.starts_with(".insn r4 0x5B, 3,")) // m2ndp.wait (sync)
      return Primitive{"sync()", kTask | kSubtask};
  }
  return std::nullopt;
}

/// The call site an inlined op came from, so errors point at user code.
static Location userLoc(Location loc) {
  while (auto cs = dyn_cast<mlir::CallSiteLoc>(loc))
    loc = cs.getCaller();
  return loc;
}

static std::string allowedList(unsigned allowed) {
  std::string s;
  for (unsigned bit : {kTask, kSubtask, kMinitask})
    if (allowed & bit)
      s += (s.empty() ? "@" : ", @") + roleName(bit).str();
  return s;
}

struct FractraRoleCheckPass
    : impl::FractraRoleCheckBase<FractraRoleCheckPass> {
  void runOnOperation() override;
};

void FractraRoleCheckPass::runOnOperation() {
  mlir::ModuleOp module = getOperation();
  SymbolTable symtab(module);

  // How a function was first reached under a role: the call into it and the
  // caller, for the "called from here" notes.
  struct Reach {
    Operation *via = nullptr;
    FuncOp from;
  };
  llvm::DenseMap<std::pair<Operation *, unsigned>, Reach> seen;
  SmallVector<std::pair<FuncOp, unsigned>> worklist;

  for (FuncOp func : module.getOps<FuncOp>()) {
    auto role = func->getAttrOfType<StringAttr>("fractra.role");
    if (unsigned bit = role ? roleBit(role.getValue()) : 0) {
      seen[{func, bit}] = Reach{};
      worklist.push_back({func, bit});
    }
  }
  if (worklist.empty())
    return;

  bool failed = false;
  while (!worklist.empty()) {
    auto [func, bit] = worklist.pop_back_val();
    func.walk([&, func = func, bit = bit](Operation *op) {
      if (std::optional<Primitive> p = classify(op); p && !(p->allowed & bit)) {
        failed = true;
        // Calls from the role method down to `op`, root side first.
        SmallVector<Operation *> path;
        FuncOp root = func;
        for (Reach r = seen.lookup({root, bit}); r.via;
             root = r.from, r = seen.lookup({root, bit}))
          path.push_back(r.via);
        std::reverse(path.begin(), path.end());
        Operation *first = path.empty() ? op : path.front();
        auto diag = mlir::emitError(userLoc(first->getLoc()))
                    << "'" << p->name << "' is not allowed in a @"
                    << roleName(bit) << " (allowed in "
                    << allowedList(p->allowed) << ")";
        for (size_t i = 1; i < path.size(); ++i)
          diag.attachNote(userLoc(path[i]->getLoc())) << "reached through here";
        diag.attachNote(root.getLoc()) << "in this @" << roleName(bit);
        return;
      }
      auto call = dyn_cast<KGENCallOpInterface>(op);
      if (!call)
        return;
      SymbolRefAttr sym = call.getCalleeSymbol();
      auto callee = sym ? symtab.lookup<FuncOp>(sym.getRootReference())
                        : FuncOp();
      // Another role's method is checked as its own root.
      if (!callee || callee->hasAttr("fractra.role"))
        return;
      if (seen.try_emplace({callee, bit}, Reach{op, func}).second)
        worklist.push_back({callee, bit});
    });
  }
  if (failed)
    signalPassFailure();
}

} // namespace
// FRACTRA END
