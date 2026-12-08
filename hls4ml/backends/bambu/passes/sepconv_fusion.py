from collections import OrderedDict

from hls4ml.backends.bambu.passes.convolution_templates import Conv2DConfigTemplate
from hls4ml.backends.bambu.passes.pointwise import PointwiseConv2DConfigTemplate
from hls4ml.backends.fpga.fpga_layers import PointwiseConv2D
from hls4ml.backends.template import FunctionCallTemplate, LayerConfigTemplate
from hls4ml.model.layers import DepthwiseConv2D, Layer, ZeroPadding2D, register_layer
from hls4ml.model.optimizer import OptimizerPass


class FusedSeparableConv2D(Layer):
    """Bambu io_stream graph node for the FIFO-free local SeparableConv2D kernel."""

    def initialize(self):
        # The fusion pass transfers the finalized pointwise output variable and
        # all four weight variables before constructing this node.
        pass


def _can_absorb_padding(model, padding, depthwise):
    if not isinstance(padding, ZeroPadding2D):
        return False
    if padding.get_output_nodes() != [depthwise]:
        return False
    if padding.outputs[0] in model.outputs:
        return False
    if padding.get_attr('data_format') != 'channels_last':
        return False
    if padding.get_attr('out_height') != depthwise.get_attr('in_height'):
        return False
    if padding.get_attr('out_width') != depthwise.get_attr('in_width'):
        return False
    if padding.get_attr('n_chan') != depthwise.get_attr('n_chan'):
        return False

    pad_in_type = padding.get_input_variable().type
    dw_in_type = depthwise.get_input_variable().type
    if pad_in_type.precision != dw_in_type.precision:
        return False
    if getattr(pad_in_type, 'n_pack', None) != 1 or getattr(pad_in_type, 'n_elem', None) != depthwise.get_attr('n_chan'):
        return False
    return True


class FuseDepthwisePointwise2D(OptimizerPass):
    """Fuse supported Bambu io_stream [ZeroPadding2D ->] DepthwiseConv2D -> PointwiseConv2D patterns."""

    def match(self, node):
        model = node.model
        if model.config.get_config_value('IOType') != 'io_stream':
            return False
        if not isinstance(node, PointwiseConv2D):
            return False

        pointwise = node
        depthwise = pointwise.get_input_node()
        if not isinstance(depthwise, DepthwiseConv2D):
            return False
        if depthwise.get_output_nodes() != [pointwise]:
            return False
        if depthwise.outputs[0] in model.outputs or pointwise.outputs[0] in depthwise.outputs:
            return False

        for layer in (depthwise, pointwise):
            if layer.get_attr('data_format') != 'channels_last':
                return False
            if layer.get_attr('strategy') not in ('latency', 'resource'):
                return False
            if layer.get_attr('parallelization_factor', 1) != 1:
                return False
            if any(layer.get_attr(name) != 0 for name in ('pad_top', 'pad_bottom', 'pad_left', 'pad_right')):
                return False

        if depthwise.get_attr('n_partitions') != depthwise.get_attr('out_height') * depthwise.get_attr('out_width'):
            return False
        if depthwise.get_attr('implementation') != 'linebuffer':
            return False
        if (depthwise.get_attr('filt_height'), depthwise.get_attr('filt_width')) != (3, 3):
            return False
        if (pointwise.get_attr('filt_height'), pointwise.get_attr('filt_width')) != (1, 1):
            return False
        if (depthwise.get_attr('stride_height'), depthwise.get_attr('stride_width')) != (1, 1):
            return False
        if (pointwise.get_attr('stride_height'), pointwise.get_attr('stride_width')) != (1, 1):
            return False
        if (depthwise.get_attr('dilation_height', 1), depthwise.get_attr('dilation_width', 1)) != (1, 1):
            return False
        if (pointwise.get_attr('dilation_height', 1), pointwise.get_attr('dilation_width', 1)) != (1, 1):
            return False
        if depthwise.get_attr('n_filt') != depthwise.get_attr('n_chan'):
            return False
        if depthwise.get_attr('n_filt') != pointwise.get_attr('n_chan'):
            return False
        if depthwise.get_attr('out_height') != pointwise.get_attr('in_height'):
            return False
        if depthwise.get_attr('out_width') != pointwise.get_attr('in_width'):
            return False

        dw_in_type = depthwise.get_input_variable().type
        dw_out_type = depthwise.get_output_variable().type
        pw_out_type = pointwise.get_output_variable().type
        if getattr(dw_in_type, 'n_pack', None) != 1 or getattr(dw_in_type, 'n_elem', None) != depthwise.get_attr('n_chan'):
            return False
        if getattr(dw_out_type, 'n_pack', None) != 1 or getattr(dw_out_type, 'n_elem', None) != depthwise.get_attr('n_filt'):
            return False
        if getattr(pw_out_type, 'n_pack', None) != 1 or getattr(pw_out_type, 'n_elem', None) != pointwise.get_attr('n_filt'):
            return False

        return True

    def transform(self, model, pointwise):
        depthwise = pointwise.get_input_node()
        candidate_pad = depthwise.get_input_node()
        padding = candidate_pad if _can_absorb_padding(model, candidate_pad, depthwise) else None

        depthwise_config_cpp = Conv2DConfigTemplate().format(depthwise)
        pointwise_config_cpp = PointwiseConv2DConfigTemplate().format(pointwise)
        output_name = pointwise.outputs[0]

        if padding is not None:
            fused_inputs = padding.inputs.copy()
            source_height = padding.get_attr('in_height')
            source_width = padding.get_attr('in_width')
            pad_top = padding.get_attr('pad_top')
            pad_bottom = padding.get_attr('pad_bottom')
            pad_left = padding.get_attr('pad_left')
            pad_right = padding.get_attr('pad_right')
            removed_layers = (padding, depthwise)
            removed_outputs = set(padding.outputs + depthwise.outputs)
        else:
            fused_inputs = depthwise.inputs.copy()
            source_height = depthwise.get_attr('in_height')
            source_width = depthwise.get_attr('in_width')
            pad_top = 0
            pad_bottom = 0
            pad_left = 0
            pad_right = 0
            removed_layers = (depthwise,)
            removed_outputs = set(depthwise.outputs)

        attributes = {
            output_name: pointwise.get_output_variable(),
            'depthwise_config_cpp': depthwise_config_cpp,
            'pointwise_config_cpp': pointwise_config_cpp,
            'depthwise_config_index': depthwise.index,
            'pointwise_config_index': pointwise.index,
            'depthwise_layer_name': depthwise.name,
            'pointwise_layer_name': pointwise.name,
            'depthwise_weight': depthwise.get_weights('weight'),
            'depthwise_bias': depthwise.get_weights('bias'),
            'pointwise_weight': pointwise.get_weights('weight'),
            'pointwise_bias': pointwise.get_weights('bias'),
            'depthwise_result_t': depthwise.get_output_variable().type,
            'depthwise_accum_t': depthwise.get_attr('accum_t'),
            'pointwise_accum_t': pointwise.get_attr('accum_t'),
            'source_height': source_height,
            'source_width': source_width,
            'pad_top': pad_top,
            'pad_bottom': pad_bottom,
            'pad_left': pad_left,
            'pad_right': pad_right,
            'trace': pointwise.get_attr('trace', False),
        }

        fused = model.make_node(
            'FusedSeparableConv2D',
            pointwise.name,
            attributes,
            fused_inputs,
            outputs=pointwise.outputs.copy(),
        )

        model.replace_node(pointwise, fused)
        model.graph = OrderedDict((name, layer) for name, layer in model.graph.items() if layer not in removed_layers)
        for output in removed_outputs:
            model.output_vars.pop(output, None)
        return True


class FusedSeparableConv2DConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(FusedSeparableConv2D)

    def format(self, node):
        child_configs = node.get_attr('depthwise_config_cpp') + '\n' + node.get_attr('pointwise_config_cpp')
        master_config = f"""struct config{node.index} {{
    typedef config{node.get_attr('depthwise_config_index')} depthwise_config;
    typedef config{node.get_attr('pointwise_config_index')} pointwise_config;
    static const unsigned source_height = {node.get_attr('source_height')};
    static const unsigned source_width = {node.get_attr('source_width')};
    static const unsigned pad_top = {node.get_attr('pad_top')};
    static const unsigned pad_bottom = {node.get_attr('pad_bottom')};
    static const unsigned pad_left = {node.get_attr('pad_left')};
    static const unsigned pad_right = {node.get_attr('pad_right')};
}};\n"""
        return child_configs + '\n' + master_config


class FusedSeparableConv2DFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(
            FusedSeparableConv2D,
            include_header=['nnet_utils/nnet_conv2d.h', 'nnet_utils/nnet_sepconv2d_fused_stream.h'],
        )

    def format(self, node):
        params = self._default_function_params(node)
        return (
            f'nnet::separable_conv_2d_local_cl<'
            f'{params["input_t"]}, {node.get_attr("depthwise_result_t").name}, '
            f'{params["output_t"]}, {params["config"]}>('
            f'{params["input"]}, {params["output"]}, '
            f'{node.get_weights("depthwise_weight").name}, {node.get_weights("pointwise_weight").name}, '
            f'{node.get_weights("depthwise_bias").name}, {node.get_weights("pointwise_bias").name});'
        )


def register_sepconv_fusion(backend):
    register_layer('FusedSeparableConv2D', FusedSeparableConv2D)
    backend.register_pass('fuse_depthwise_pointwise_2d', FuseDepthwisePointwise2D)
    backend.register_template(FusedSeparableConv2DConfigTemplate)
    backend.register_template(FusedSeparableConv2DFunctionTemplate)
