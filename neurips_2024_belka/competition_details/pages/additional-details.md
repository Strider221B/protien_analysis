# Additional Details

## **Chemical Representations**
One of the goals of this competition is to explore and compare many different ways of representing molecules. Small molecules [have](https://jcheminf.biomedcentral.com/articles/10.1186/s13321-020-00460-5) [been](https://wires.onlinelibrary.wiley.com/doi/10.1002/wcms.1603) [represented](https://pubs.acs.org/doi/10.1021/acsinfocus.7e7006?ref=infocus%2FAI_&%20Machine%20Learning) [with](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10689004/) SMILES, graphs, 3D structures, and more, including more esoteric methods [such as spherical convolutional neural nets](https://arxiv.org/abs/1801.10130). We encourage competitors to explore not only different methods of making predictions but also to try different ways of representing the molecules.

We provide the molecules in SMILES format.

### **SMILES**
SMILES is a concise string notation used to represent the structure of chemical molecules. It encodes the molecular graph, including atoms, bonds, connectivity, and stereochemistry as a linear sequence of characters, by traversing the molecule graph. SMILES is widely used in machine learning applications for chemistry, such as molecular property prediction, drug discovery, and materials design, as it provides a standardized and machine-readable format for representing and manipulating chemical structures.

The SMILES in this dataset should be sufficient to be translated into any other chemical representation format that you want to try. A simple way to perform some of these translations is with [RDKit](https://www.rdkit.org/docs/GettingStartedInPython.html).
 
## **Details about the experiments**
### **DELs are libraries of small molecules with unique DNA barcodes covalently attached**
Traditional [high-throughput screening](https://www.nature.com/articles/nrd3368) requires keeping individual small molecules in separate, identifiable tubes and demands a lot of liquid handling to test each one of those against the protein target of interest in a separate reaction. The logistical overhead of these efforts tends to restrict screening collections, called libraries, to 50K-5M small molecules. A scalable solution to this problem, DNA-encoded chemical libraries, was [described in 2009](https://www.nature.com/articles/nchembio.211). As DNA sequencing got [cheaper and cheaper](https://www.genome.gov/about-genomics/fact-sheets/Sequencing-Human-Genome-cost), it became clear that DNA itself could be used as a label to identify, and deconvolute, collections of molecules in a complex mixture. [DELs](https://www.nature.com/articles/s41573-023-00713-6) [leverage](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8369695/) this DNA sequencing technology.

These barcoded small molecules are in a pool (many in a single tube, rather than one tube per small molecule) and are exposed to the protein target of interest in solution. The protein target of interest is then rinsed to remove small molecules in the DEL that don’t bind the target, and the remaining binders are collected and their DNA sequenced.

### **DELs are manufactured by combining different building blocks**
An intuitive way to think about DELs is to imagine a Mickey Mouse head as an example of a small molecule in the DEL. We attach the DNA barcode to Mickey’s chin. Mickey’s left ear is connected by a zipper; Mickey’s right ear is connected by velcro. These attachment points of zippers and velcro are analogies to different chemical reactions one might use to construct the DEL. 

We could purchase ten different Mickey Mouse faces, ten different zipper ears, and ten different velcro ears, and use them to construct our small molecule library. By creating every combination of these three, we’ll have 1,000 small molecules, but we only needed thirty building blocks (faces and ears) to make them. This combinatorial approach is what allows DELs to have so many members: the library in this competition is composed of 133M small molecules. The 133M small molecule library used here, AMA014, was provided by [AlphaMa](https://www.alphama.com.cn/en/about/). It has a triazine core and superficially resembles the DELs described [here](https://www.nature.com/articles/nchembio.211).
![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1095143%2F1901c6caa0c6c011617f4dec525d7bbe%2FKaggle%20v2%20(1).png?generation=1712179256934503&alt=media)
