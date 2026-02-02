# facemorph-dcgan

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A project that allow user to train a dcgan model can transform a photo into face morph parameters.

![Example effect](assets/Image1.png)

![Training state](training_loss.png)

## Getting Started
### Requirements ###

- The code runs on both Windows and Linux.
- For compatibility reasons, we use CUDA 10.0, PyTorch 1.4 and Tensorflow 1.14.
- [Basel Face Model 2009 (BFM09)](https://faces.dmi.unibas.ch/bfm/main.php?nav=1-0&id=basel_face_model). 
- [Expression Basis (transferred from Facewarehouse by Guo et al.)](https://github.com/Juyong/3DFace).
- [A modified version of PyTorch3D](https://github.com/Agent-INF/pytorch3d/tree/3dface). Since there is a [bug](https://github.com/facebookresearch/pytorch3d/issues/192) of boardcasting in the official version, we use our modified version.


## Acknowledgement:

This project is based on the following paper:

	@inproceedings{lin2021meingame,
	    title={MeInGame: Create a Game Character Face from a Single Portrait},
	    author={Lin, Jiangke and Yuan, Yi and Zou, Zhengxia},
	    booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
	    year={2021}
	}

