"""FAF_UNet integration with the nnU-Net v2 training and prediction pipeline."""
from copy import deepcopy

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans


class nnUNetTrainerFAF_UNet(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        kwargs = deepcopy(configuration_manager.network_arch_init_kwargs)
        if 'n_conv_per_stage' not in kwargs:
            raise ValueError('FAF_UNet requires PlainConvUNet plans. '
                             'Use -pl ExperimentPlanner; residual-encoder plans are not supported.')
        decoder_convs = kwargs['n_conv_per_stage_decoder']
        if isinstance(decoder_convs, int):
            decoder_convs = [decoder_convs] * (kwargs['n_stages'] - 1)
        if any(n < 2 for n in decoder_convs):
            raise ValueError('FAF_UNet ASAC decoder requires at least two convolutions per stage.')
        features = kwargs['features_per_stage']
        features = [features] if isinstance(features, int) else features
        if min(features) < 16:
            raise ValueError('V-CEG reduction=16 requires at least 16 channels per stage.')
        # FCVC pools by four before its strided convolution in every encoder block.
        size = list(configuration_manager.patch_size)
        for stride in kwargs['strides']:
            if min(size) < 4:
                raise ValueError('Planned encoder features are too small for FCVC pooling_r=4. '
                                 'Use a larger patch or fewer encoder stages.')
            stride = [stride] * len(size) if isinstance(stride, int) else stride
            size = [(n + s - 1) // s for n, s in zip(size, stride)]
            if min(size) < 4:
                raise ValueError('FCVC encoder needs feature edges >=4 for repeated convolutions.')
        return get_network_from_plans(
            'nnunetv2.network_architecture.FAF_UNet.FAF_UNet',
            kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision,
        )
