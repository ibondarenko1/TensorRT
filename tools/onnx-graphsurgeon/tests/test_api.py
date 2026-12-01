#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from onnx_graphsurgeon.importers.onnx_importer import OnnxImporter, import_onnx
import onnx_graphsurgeon as gs

from onnx_models import identity_model

import tempfile
import onnx


def test_local_function_overloads_survive_copy_and_sort():
    helper = onnx.helper
    domain = "example.local"
    opset = helper.make_opsetid("", 18)
    functions = []
    calls = []
    outputs = []
    for tag, op in (("positive", "Identity"), ("negative", "Neg")):
        functions.append(
            helper.make_function(
                domain,
                "Unary",
                ["x"],
                ["y"],
                [helper.make_node(op, ["x"], ["y"])],
                [opset],
                overload=tag,
            )
        )
        calls.append(
            helper.make_node("Unary", ["x"], [tag], domain=domain, overload=tag)
        )
        outputs.append(helper.make_tensor_value_info(tag, onnx.TensorProto.FLOAT, [1]))
    graph = helper.make_graph(
        calls,
        "test",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])],
        outputs,
    )
    model = helper.make_model(
        graph,
        opset_imports=[opset, helper.make_opsetid(domain, 1)],
        functions=functions,
        ir_version=10,
    )
    onnx.checker.check_model(model)
    result = gs.export_onnx(gs.import_onnx(model).copy().toposort())
    onnx.checker.check_model(result)
    assert [node.overload for node in result.graph.node] == ["positive", "negative"]
    assert {func.overload: func.node[0].op_type for func in result.functions} == {
        "positive": "Identity",
        "negative": "Neg",
    }


class TestApi(object):
    def setup_method(self):
        self.imported_graph = import_onnx(identity_model().load())

    def test_import(self):
        graph = gs.import_onnx(identity_model().load())
        assert graph == self.imported_graph

    def test_export(self):
        with tempfile.NamedTemporaryFile() as f:
            onnx_model = gs.export_onnx(self.imported_graph)
            assert onnx_model
            assert import_onnx(onnx_model) == self.imported_graph

    def test_model_doc_string_round_trip(self):
        onnx_model = identity_model().load()
        onnx_model.doc_string = "model doc string"
        graph = gs.import_onnx(onnx_model)
        assert graph.model_doc_string == "model doc string"

        exported_model = gs.export_onnx(graph)
        assert exported_model.doc_string == "model doc string"
