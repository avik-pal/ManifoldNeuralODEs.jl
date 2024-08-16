using ReTestItems, ManifoldNeuralODEs
using InteractiveUtils, Hwloc

@info sprint(versioninfo)

const RETESTITEMS_NWORKERS = parse(
    Int, get(ENV, "RETESTITEMS_NWORKERS", string(min(Hwloc.num_physical_cores(), 4))))

ReTestItems.runtests(
    ManifoldNeuralODEs; nworkers=RETESTITEMS_NWORKERS, testitem_timeout=3600)
