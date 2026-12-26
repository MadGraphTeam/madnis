"""
This module contains functions and classes to train neural importance sampling networks and
evaluate the integration and sampling performance.
"""

from .buffer import Buffer, ChannelBuffer
from .channel_grouping import ChannelData, ChannelGroup, ChannelGrouping
from .integrand import Integrand
from .integrator import Integrator, SampleBatch, TrainingStatus
from .losses import (
    kl_divergence,
    kl_divergence_softclip,
    multi_channel_loss,
    rkl_divergence,
    stratified_variance,
    stratified_variance_softclip,
    variance,
)
from .metrics import (
    IntegrationMetrics,
    UnweightingMetrics,
    integration_metrics,
    truncated_max_weight,
    unweighting_metrics,
)
from .monitoring import StatusPrinter, StepTiming, TrainingStatistics
from .singularities import (
    Singularity,
    find_singularities,
    implicit_center,
    point_integrand,
    refine_center,
    surfaces_integrand,
)
from .vegas_pretraining import VegasPreTraining

__all__ = [
    "Integrator",
    "TrainingStatus",
    "TrainingStatistics",
    "StepTiming",
    "StatusPrinter",
    "SampleBatch",
    "Integrand",
    "Buffer",
    "ChannelBuffer",
    "multi_channel_loss",
    "stratified_variance",
    "stratified_variance_softclip",
    "variance",
    "kl_divergence",
    "kl_divergence_softclip",
    "rkl_divergence",
    "ChannelGroup",
    "ChannelData",
    "ChannelGrouping",
    "UnweightingMetrics",
    "unweighting_metrics",
    "truncated_max_weight",
    "IntegrationMetrics",
    "integration_metrics",
    "VegasPreTraining",
    "Singularity",
    "find_singularities",
    "implicit_center",
    "refine_center",
    "surfaces_integrand",
    "point_integrand",
]
