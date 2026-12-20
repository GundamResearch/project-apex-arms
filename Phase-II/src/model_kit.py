"""Issue the reuse notes beside the editable project. Original contributors retain their rights."""
from package_lab import *
RIGHTS="""# PROJECT APEX · Credits and reuse

## Reference anatomy

William I. Sellers, Stuart B. Pond, Charlotte A. Brassey, Philip L. Manning and Karl T. Bates (2017).
*Investigating the running abilities of Tyrannosaurus rex using stress-constrained multibody dynamic analysis.*
PeerJ 5 e3420. [Article](https://doi.org/10.7717/peerj.3420) · [Digital model and archive](https://doi.org/10.6084/m9.figshare.4700275.v1).
The reference model of BHI 3033 is a reconstruction. Geometry from this source is adapted under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

APEX extracts and reframes the reference meshes, separates components, mirrors the right forelimb,
adds an 18 mm provisional spacer at the elbow, changes the axis and poses, and adds display materials,
lighting, an idealized test object, contact markers, load metadata and motion. The Web version includes
reduced non-contact geometry and calculated vertex shading. The two full-resolution editor files preserve
the reconstructed hard geometry in this adapted pose. Segmentation is a computational convenience.
No licence or scientific validation of a living animal's performance is implied.

## Additional inputs to the web assets

- C. R. Scotese and N. M. Wright (2018). [PALEOMAP PaleoDEMs](https://doi.org/10.5281/zenodo.5460860), CC BY 4.0. Transformed grids, travel networks, sampled moving sites and relief display.
- A. T. Kocsis and C. R. Scotese (2023). [PaleoMAP PaleoCoastlines v7.3](https://doi.org/10.5281/zenodo.7994000), CC BY 4.0. Joined, sector-clipped and rounded for display.
- See the browser release's about.html and the research archive's input manifests for climate and ecological inputs. The editor scene has no online textures or linked external files.

When reusing third-party source material or its adaptations, keep credit, licence and source URLs, state changes
and respect any further applicable conditions. Attribution does not imply endorsement. No blanket licence is
assigned here to the rest of the research project. There are no bundled third-party modelling programs.

## 中文

参考骨架出自 Sellers 等人 2017 年公开的 BHI 3033 数字重建，已转换坐标、拆分部件、镜像右前肢、
加入模型间隙并改变了肩部转动方向。网页版本还简化了非接触表面并计算了顶点明暗。地球数据经投影、
计算、裁切和显示精度处理。复用上述第三方资料及其改编内容时，请保留原作者、材料链接、许可链接，
并注明改动。其他研究成果需分别核对许可情况。
"""
README="""# PROJECT APEX · The mechanism

Open **PROJECT APEX.blend** in Blender 5.3. The scene is self-contained, in metres.
No scripts or add-ons need to be activated. The default camera is 01 Specimen. Cameras
03 Load, 04 Reach, 08 Front and 10 Ventral show the task from closer viewpoints.
Camera 11 Lateral shows the whole reconstruction with minimal perspective.
For a small viewer, import **APEX_reach.glb**. See LICENSE.md before sharing.

## Reading the scene

The selected test is axis1, a conditional example for the reconstructed BHI 3033 body.
The shafts keep their reference lengths. Both arms mirror the right side.
A 7.55711° adjustment to the direction of the shoulder axis, at azimuth 319.66564° in
the study frame, lets a 60° excursion reach a broad ellipsoid of 60 kg. The wrist stays
neutral. Squeeze is 320 N per side. Contact geometry and force limits are model inputs.
No new measurement of the fossil shoulder is implied.

- Frame 1 begins unloaded. Frame 121 is contact. The approach is sampled quasistatically.
- Frames 121–241 exchange external support for model reactions at fixed geometry. Select
  the load to inspect the keyed properties. A static pose in this part is intentional.
- The Blender timeline plays at 60 fps. Its time axis is a display convention. The separate
  physical pitch test in the laboratory has a clock in seconds.
- The glTF geometry track carries the first 121 samples with two shoulders animated together.
  Importers do not preserve the custom load curves. Use motion.json or the .blend for those.
- These surfaces omit soft tissues and do not establish viable grasping or feeding in life.

The editor archive contains 172 meshes and 3,188,050 body triangles. The accompanying
Validation files check geometry and start positions, claw endpoints across all 241 samples,
mirroring, and the GLB re-import. Reported errors measure round-trip fidelity. They say
nothing about reconstruction uncertainty. The study uses a hip-centred frame with +X
anterior, +Y anatomical left and +Z upward. Blender's standard glTF conversion is used.

## Files and regeneration

**Source/cabinet.npz** contains coordinates, faces and segment arrays. **cabinet.json**
contains their manifest. **motion.json** holds 16 numerical trials and **motion.npz** holds
associated arrays. **Source/build_cabinet.py** uses those files and Blender's bundled NumPy.
**Plates/** contains rendered PNGs. **Web/** contains the mobile-friendly derivative meshes,
body model, atlas and solver input for the separate APEX Laboratory. **Source/Research/**
contains the generation and test scripts that interface with the main research source tree.
They require that study's inputs. The stand-alone editor build uses only Source's top-level files.

These PowerShell examples assume Blender 5.3 is on PATH. Run in a working copy of this folder.
Each command that writes a file uses the separate Rebuild directory. Keep the shell's temporary
directory on your designated working drive. Inspect the human-readable scripts before running.

~~~
New-Item -ItemType Directory -Path Rebuild -Force
$renderPath=(Resolve-Path -LiteralPath Rebuild).Path
blender --background --factory-startup --disable-autoexec --python-exit-code 3 --python Source/build_cabinet.py -- build Rebuild/Test.blend
blender --background --factory-startup --disable-autoexec Rebuild/Test.blend --python-exit-code 3 --python Source/cabinet_check.py -- Rebuild export
blender --background --factory-startup --disable-autoexec --python-exit-code 3 --python Source/cabinet_check.py -- Rebuild import
blender --background --factory-startup --disable-autoexec Rebuild/Test.blend --python-exit-code 3 --python Source/plates.py -- "$renderPath" "Check,03,1600,1100,32,121,alpha"
~~~

## 中文速查

用 Blender 5.3 打开 PROJECT APEX.blend。单位为米，内部已含材质、灯光与相机，无需执行脚本。
第 1 帧开始，第 121 帧接触，第 241 帧外部支撑降为零。接触后的骨架保持静止，变化记录在负载的
自定义属性中。GLB 保留几何运动，完整受力轨迹见 .blend 与 motion.json。渲染图在 Plates 文件夹。
肩部方向偏转是模型假设，这个例子只能说明在给定条件下存在一条可行路径，不能据此判断活体能力。
复用时见 LICENSE.md。
"""
if __name__=='__main__':
    for key,doc in [('LICENSE.md',RIGHTS),('README.md',README)]:
        (LIB/key).write_text(doc,encoding='utf8',newline='\n')
