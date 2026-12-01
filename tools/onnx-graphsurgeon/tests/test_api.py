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


def test_value_info_round_trip_after_copy():
    for sparse in (False, True):
        make_value_info = (
            onnx.helper.make_sparse_tensor_value_info
            if sparse
            else onnx.helper.make_tensor_value_info
        )
        value_type = "sparse_tensor_type" if sparse else "tensor_type"
        graph_input = make_value_info("x", onnx.TensorProto.FLOAT, [2, 2])
        graph_output = make_value_info("x", onnx.TensorProto.FLOAT, [2, 2])
        model = onnx.helper.make_model(
            onnx.helper.make_graph(
                [],
                "value_info_copy",
                [graph_input],
                [graph_output],
            ),
            opset_imports=[onnx.helper.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(model, full_check=True)

        graph = gs.import_onnx(model)
        exported = gs.export_onnx(graph.copy())

        onnx.checker.check_model(exported, full_check=True)
        for value_info in (exported.graph.input[0], exported.graph.output[0]):
            assert value_info.type.HasField(value_type)
            assert [
                dim.dim_value for dim in getattr(value_info.type, value_type).shape.dim
            ] == [2, 2]
