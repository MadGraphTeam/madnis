Integrable singularities
========================

Many integrands diverge at the edge or inside of the integration domain, but have a finite integral.
In one dimension, an example is :math:`f(x) = |x-c|^{-a}` with :math:`a<1`. The normalizing flow in
MadNIS is based on splines and has a finite density. Close to the singularity, the weights therefore
grow like the integrand, and their variance is infinite for :math:`a \geq 1/2`. A longer training or
a VEGAS initialization cannot change this. This page describes mappings with a density
:math:`|x-c|^{-p}`, which lead to bounded weights for :math:`p \geq a` and to a finite variance for
:math:`p > 2a-1`. All of them should be used with double precision.

Singularities at the edges
--------------------------

Often, it is only known that there could be singularities at the edges of the integration domain,
but not in which variables or how strong they are. The class
:py:class:`EndpointMap <madnis.nn.EndpointMap>` has one trainable exponent for each edge in every
dimension. It is passed to the flow as its ``mapping``.

.. code-block:: python

    import torch
    from madnis.integrator import Integrator
    from madnis.nn import EndpointMap

    torch.set_default_dtype(torch.float64)

    def f(x):
        return x[:, 0]**-0.8 * (1 - x[:, 1])**-0.5 * (1 + x[:, 2])

    mapping = EndpointMap(dims=3)
    integrator = Integrator(f, dims=3, flow_kwargs={"mapping": mapping})
    integrator.train(500)
    print(mapping.exponents())

The numbers :math:`x` and :math:`1-x` have a different precision for :math:`x \to 0` and
:math:`x \to 1`. Singularities with :math:`a \gtrsim 0.7` should therefore be at :math:`x=0`.

The mapping can be combined with
:py:class:`VegasPreTraining <madnis.integrator.VegasPreTraining>`. The VEGAS grid is then converted
to the variables in front of the mapping when the flow is initialized.

In a multi-channel integration, the channels can have different singularities. A list with one
mapping per channel, ``{"mapping": [EndpointMap(dims=3) for _ in range(channel_count)]}``, gives every
channel its own exponents.

Finding singularities
---------------------

The function :py:func:`find_singularities <madnis.integrator.find_singularities>` evaluates the
integrand on random lines in all directions and returns the positions and exponents of the
singularities that it finds. It only needs the values of the integrand.

.. code-block:: python

    from madnis.integrator import find_singularities

    def f(x):
        return (x[:, 1] - 0.3).abs()**-0.7 * (1 + x[:, 0])

    (singularity, ) = find_singularities(f, dims=2)
    print(singularity.dim, singularity.position, singularity.exponent, singularity.fixed)

If the position is the same on all lines, we can use it to build a
:py:class:`SingularityMap <madnis.nn.SingularityMap>`. Its method
:py:meth:`wrap <madnis.nn.SingularityMap.wrap>` returns an integrand without the singularity. With the
argument ``exponents``, points that are closer to the singularity than the numerical precision are
extrapolated with the power law.

.. code-block:: python

    from madnis.nn import SingularityMap

    a = singularity.exponent
    mapping = SingularityMap({singularity.dim: singularity.position}, p=a)
    integrator = Integrator(mapping.wrap(f, exponents=[a]), dims=2)
    integrator.train(100)

Singular surfaces
-----------------

The position of the singularity can also depend on the other variables. In this case, it is given as
a function. The integrand can use the distance to the singularity as its second argument to avoid
numerical cancellations.

.. code-block:: python

    def center(x):
        return 0.5 + 0.3 * torch.sin(2 * torch.pi * x[:, 0])

    def f(x, distances):
        return distances[:, 0].abs()**-0.7 * torch.exp(-x[:, 0])

    integrator = Integrator(SingularityMap({1: center}, p=0.7).wrap(f), dims=2)

If there is only an implicit equation :math:`D(x)=0` for the surface,
:py:func:`implicit_center <madnis.integrator.implicit_center>` solves it numerically. The position has
to be precise. If it is wrong by :math:`\delta`, the variance is still infinite and the relative
standard deviation for a given number of points only decreases like :math:`\delta^{a(1-a)}`.

A position that is only known approximately, for example from a small network trained on the points
found by :py:func:`find_singularities <madnis.integrator.find_singularities>`, can be improved with a
few evaluations of the integrand for every point.

.. code-block:: python

    from madnis.integrator import refine_center

    def f(x):
        return (x[:, 1] - center(x)).abs()**-0.7 * torch.exp(-x[:, 0])

    def approximate(x):
        return center(x) + 1e-3

    refined = refine_center(f, approximate, dim=1, exponent=0.7)
    mapping = SingularityMap({1: refined}, p=0.7)
    integrator = Integrator(mapping.wrap(f, exponents=[0.7]), dims=2)

Integrands with several singular surfaces or an isolated singular point need several channels. They
can be constructed with the functions
:py:func:`surfaces_integrand <madnis.integrator.surfaces_integrand>` and
:py:func:`point_integrand <madnis.integrator.point_integrand>`.

.. code-block:: python

    from madnis.integrator import point_integrand, stratified_variance

    def f(x, distances):
        return 1 / distances.square().sum(dim=1)

    integrand = point_integrand(f, position=[0.3, 0.6, 0.5], exponent=2.0)
    integrator = Integrator(integrand, loss=stratified_variance)
