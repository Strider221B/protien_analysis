# CAFA

The Critical Assessment of Functional Annotation (CAFA) is a challenge designed to provide a large-scale assessment of computational methods dedicated to predicting protein function, using a prospective evaluation mechanism. The CAFA organizers provide a large number of protein sequences (target set). The predictors then predict the function of these proteins by associating them with Gene Ontology (GO) terms or other functional annotations (varying challenge to challenge). Following the prediction deadline, the organizers wait for several months. During that time, some proteins whose functions were not supported by experimental evidence before the prediction deadline will gain such experimental support (e.g., a paper reporting on what the protein does is published during the wait time). Those proteins constitute the benchmark (test) set, against which the methods are tested.

CAFA is a community-wide effort whose goal is to help understand the state of affairs in computational protein function prediction and drive the field forward. The challenge started in 2010 and is held every three years. See more at our [website](https://www.biofunctionprediction.org).

Introductions to CAFA and protein function prediction are available in the following papers:
1. Radivojac P. A (not so) quick introduction to protein function prediction (2013). This text is intended primarily for computer scientists with little background in biology. [pdf](https://www.ccs.neu.edu/home/radivojac/papers/radivojac_cafa_2013.pdf)
2. Friedberg I, Radivojac P. Community-wide evaluation of computational function prediction. *Methods in Molecular Biology* (2017) 1446:133-146. [pdf](https://www.ccs.neu.edu/home/radivojac/papers/friedberg_mmb_2017.pdf)


More thorough reading describing CAFA1-3 challenges and summarizing all results:
1. Radivojac P, *et al*. A large-scale evaluation of computational protein function prediction. *Nat Methods* (2013) 10(3):221-227. [pdf](https://www.ccs.neu.edu/home/radivojac/papers/radivojac_natmethods_2013.pdf)
2. Jiang Y, *et al*. An expanded evaluation of protein function prediction methods shows an improvement in accuracy. *Genome Biol*. (2016) 17(1):184. [pdf](https://www.ccs.neu.edu/home/radivojac/papers/jiang_genomebiol_2016.pdf)
3. Zhou N, *et al*. The CAFA challenge reports improved protein function prediction and new functional annotations for hundreds of genes through experimental screens. *Genome Biol*. (2019) 20(1):244. [pdf](https://www.ccs.neu.edu/home/radivojac/papers/zhou_genomebiol_2019.pdf)

The knowledge about protein function is notoriously incomplete. Even when a paper reports on the function of a protein, and it is considered accurate, it still may not be comprehensive. That is, some other functions of this macromolecule may not have been investigated and even if they are, there is no guarantee that the researchers covered all possible environmental conditions (e.g., temperature), all possible binding partners, all possible pathogen invasions, etc. These have been reported to be open world annotations; that is, the absence of evidence for a function cannot be considered the evidence for absence of that function. It is therefore to be understood that the assessment of prediction accuracy is only an approximation of the true accuracy. 

The effects of incomplete annotations on performance evaluation vary metric to metric and have been previously discussed and studied by 

1. Huttenhower C, *et al*. The impact of incomplete knowledge on evaluation: an experimental benchmark for protein function prediction. *Bioinformatics* (2009) 25(18):2404–2410. [pdf](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2735660/pdf/btp397.pdf)
2. Dessimoz C, *et al*. CAFA and the open world of protein function predictions. *Trends Genet*. (2013) 29(11):609–610. [pdf](https://www.cell.com/action/showPdf?pii=S0168-9525%2813%2900166-2)
3. Jiang Y, *et al*. The impact of incomplete knowledge on the evaluation of protein function prediction: a structured-output learning perspective. *Bioinformatics* (2014) 30(17):i609-i616. [pdf](https://www.ccs.neu.edu/home/radivojac/papers/jiang_bioinformatics_2014.pdf)
