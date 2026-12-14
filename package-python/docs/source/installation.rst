Installation
============

You can install Perpetual via pip:

.. code-block:: bash

   pip install perpetual

You can also install Perpetual via Conda:

.. code-block:: bash

   conda install -c conda-forge perpetual

Requirements
------------

* Python >= 3.11
* numpy
* typing-extensions

Optional Dependencies
---------------------

* pandas: Enables support for training directly on Pandas DataFrames.
* polars: Enables zero-copy training support for Polars DataFrames.
* scikit-learn: Provides a scikit-learn compatible wrapper interface.
* xgboost: Lets you load models exported with ``save_as_xgboost`` in XGBoost for interoperability.
* onnx: Required to export models in ONNX standard format with ``save_as_onnx``.
* onnxruntime: Lets you run inference with exported ONNX models.
