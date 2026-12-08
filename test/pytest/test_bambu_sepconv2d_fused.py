import shutil
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

import hls4ml


def _build_single_sepconv(input_shape, filters, padding, kernel_size=(3, 3), strides=(1, 1), use_bias=True, seed=7):
    tf.keras.utils.set_random_seed(seed)
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.SeparableConv2D(
                filters=filters,
                kernel_size=kernel_size,
                strides=strides,
                padding=padding,
                depth_multiplier=1,
                data_format='channels_last',
                use_bias=use_bias,
                name='sepconv',
            ),
        ]
    )


@pytest.mark.parametrize('backend', ['Bambu'])
@pytest.mark.parametrize('padding', ['valid', 'same'])
@pytest.mark.parametrize(
    'strategy, rf',
    [
        ('Latency', 1),
        ('Resource', 1),
        ('Resource', 2),
        ('Resource', 4),
    ],
)
@pytest.mark.parametrize('use_bias', [True, False])
def test_bambu_sepconv2d_fused_csim(tmp_path, backend, padding, strategy, rf, use_bias):
    input_shape = (8, 8, 4)
    model = _build_single_sepconv(input_shape, filters=4, padding=padding, use_bias=use_bias)

    config = hls4ml.utils.config_from_keras_model(
        model,
        default_precision='ap_fixed<16,6>',
        granularity='name',
        backend=backend,
    )
    config['Model']['Strategy'] = strategy
    config['Model']['ReuseFactor'] = rf

    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(tmp_path / 'fused'),
        project_name='fused_sepconv',
        io_type='io_stream',
        backend=backend,
    )

    assert [node.class_name for node in hls_model.graph.values()] == ['Input', 'FusedSeparableConv2D']

    hls_model.compile()
    source = (Path(hls_model.config.get_output_dir()) / 'firmware/fused_sepconv.cpp').read_text()
    assert source.count('separable_conv_2d_local_cl') == 1
    assert 'zeropad2d_cl<' not in source
    assert 'depthwise_conv_2d_cl<' not in source
    assert 'pointwise_conv_2d_cl<' not in source

    inputs = np.random.default_rng(11).uniform(-0.5, 0.5, size=(4, *input_shape)).astype(np.float32)
    keras_pred = model.predict(inputs, verbose=0)
    hls_pred = hls_model.predict(inputs).reshape(keras_pred.shape)

    np.testing.assert_allclose(hls_pred, keras_pred, rtol=0.0, atol=2e-2)


@pytest.mark.parametrize('backend', ['Bambu'])
def test_bambu_sepconv2d_fused_stacked(tmp_path, backend):
    tf.keras.utils.set_random_seed(13)
    input_shape = (8, 8, 2)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.SeparableConv2D(
                filters=4,
                kernel_size=(3, 3),
                strides=(1, 1),
                padding='same',
                depth_multiplier=1,
                data_format='channels_last',
                use_bias=True,
                name='sepconv1',
            ),
            tf.keras.layers.SeparableConv2D(
                filters=3,
                kernel_size=(3, 3),
                strides=(1, 1),
                padding='valid',
                depth_multiplier=1,
                data_format='channels_last',
                use_bias=True,
                name='sepconv2',
            ),
        ]
    )

    config = hls4ml.utils.config_from_keras_model(
        model,
        default_precision='ap_fixed<16,6>',
        granularity='name',
        backend=backend,
    )
    config['Model']['Strategy'] = 'Latency'
    config['Model']['ReuseFactor'] = 1

    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(tmp_path / 'stacked'),
        project_name='stacked_sepconv',
        io_type='io_stream',
        backend=backend,
    )

    assert [node.class_name for node in hls_model.graph.values()] == [
        'Input',
        'FusedSeparableConv2D',
        'FusedSeparableConv2D',
    ]

    hls_model.compile()
    source = (Path(hls_model.config.get_output_dir()) / 'firmware/stacked_sepconv.cpp').read_text()
    assert source.count('separable_conv_2d_local_cl') == 2

    inputs = np.random.default_rng(19).uniform(-0.5, 0.5, size=(4, *input_shape)).astype(np.float32)
    keras_pred = model.predict(inputs, verbose=0)
    hls_pred = hls_model.predict(inputs).reshape(keras_pred.shape)

    np.testing.assert_allclose(hls_pred, keras_pred, rtol=0.0, atol=2e-2)


@pytest.mark.parametrize('backend', ['Bambu'])
@pytest.mark.parametrize(
    'kernel_size, strides, io_type',
    [
        ((2, 2), (1, 1), 'io_stream'),
        ((3, 3), (2, 2), 'io_stream'),
        ((3, 3), (1, 1), 'io_parallel'),
    ],
)
def test_bambu_sepconv2d_fusion_fallback(tmp_path, backend, kernel_size, strides, io_type):
    input_shape = (8, 8, 2)
    model = _build_single_sepconv(input_shape, filters=4, padding='valid', kernel_size=kernel_size, strides=strides)

    config = hls4ml.utils.config_from_keras_model(
        model,
        default_precision='ap_fixed<16,6>',
        granularity='name',
        backend=backend,
    )
    config['Model']['Strategy'] = 'Latency'
    config['Model']['ReuseFactor'] = 1

    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(tmp_path / 'fallback'),
        io_type=io_type,
        backend=backend,
    )

    assert 'FusedSeparableConv2D' not in [node.class_name for node in hls_model.graph.values()]
    hls_model.compile()

    inputs = np.random.default_rng(23).uniform(-0.5, 0.5, size=(2, *input_shape)).astype(np.float32)
    keras_pred = model.predict(inputs, verbose=0)
    hls_pred = hls_model.predict(inputs).reshape(keras_pred.shape)
    np.testing.assert_allclose(hls_pred, keras_pred, rtol=0.0, atol=2e-2)


@pytest.mark.parametrize('backend', ['Bambu'])
@pytest.mark.parametrize('padding', ['valid', 'same'])
@pytest.mark.parametrize('strategy', ['Latency', 'Resource'])
def test_bambu_sepconv2d_fused_synth_and_cosim(tmp_path, backend, padding, strategy):
    if shutil.which('bambu') is None:
        pytest.skip('bambu not found on PATH')

    input_shape = (6, 6, 2)
    model = _build_single_sepconv(input_shape, filters=2, padding=padding, use_bias=True, seed=5)

    config = hls4ml.utils.config_from_keras_model(
        model,
        default_precision='ap_fixed<16,6>',
        granularity='name',
        backend=backend,
    )
    config['Model']['Strategy'] = strategy
    config['Model']['ReuseFactor'] = 1
    config['LayerName']['sepconv']['Precision']['result'] = 'ap_fixed<16,6>'

    inputs = np.random.default_rng(29).uniform(-0.5, 0.5, size=(2, *input_shape)).astype(np.float32)

    proj_dir = tmp_path / f'bambu_{padding}_{strategy}'
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(proj_dir),
        project_name='fused_sepconv',
        io_type='io_stream',
        backend=backend,
        part='xc7a100tcsg324-1',
        clock_period=20,
    )
    assert [node.class_name for node in hls_model.graph.values()] == ['Input', 'FusedSeparableConv2D']
    hls_model.compile()
    y_pred = hls_model.predict(inputs)

    input_data_tb = str(tmp_path / 'input.npy')
    output_data_tb = str(tmp_path / 'output.npy')
    np.save(input_data_tb, inputs)
    np.save(output_data_tb, y_pred)

    hls_model_tb = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(proj_dir),
        project_name='fused_sepconv',
        io_type='io_stream',
        backend=backend,
        part='xc7a100tcsg324-1',
        clock_period=20,
        input_data_tb=input_data_tb,
        output_data_tb=output_data_tb,
    )
    hls_model_tb.write()
    hls_model_tb.build(csim=True, synth=True, cosim=True, log_to_stdout=False)

    assert (proj_dir / 'fused_sepconv.v').exists()
    bridge_result = np.loadtxt(proj_dir / 'tb_data' / 'tb_output_predictions.dat')
    csim_result = np.loadtxt(proj_dir / 'tb_data' / 'csim_results.log')
    cosim_result = np.loadtxt(proj_dir / 'tb_data' / 'rtl_cosim_results.log')

    np.testing.assert_allclose(csim_result, bridge_result, rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(cosim_result, bridge_result, rtol=0.0, atol=1e-4)
