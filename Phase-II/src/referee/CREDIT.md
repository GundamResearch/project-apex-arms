# Reconstruction and scope

Adapted geometry by W. I. Sellers, S. B. Pond, C. A. Brassey, P. L. Manning and K. T. Bates (2017). [PeerJ 5, e3420](https://doi.org/10.7717/peerj.3420). [Archive, version 1](https://doi.org/10.6084/m9.figshare.4700275.v1). Geometry is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The verifier extracts selected vertices and triangle indices, switches units and frames, mirrors the right limb, translates the distal assembly and shoulder system and uses new mathematical test movements. This adapted version is not endorsed by the authors of the source. It does not execute their software. The reference skeleton represents a reconstruction, not a complete set of original forelimb bones of BHI 3033.

The main workflow creates these inputs with src/referee_data.py, using data/traits/arm_facts.json, the original pinned geometry archive and the declared segment model. The paired face proposals are a convenience for verifying upper bounds on separation. They contain neither inferred anatomical landmarks nor observed contact points.
