"""04_knowledge_graph_construction.py: Extract topological cubical entities and sublevel persistence relations.
Constructs multi-scale topological filtration complexes over reaction landscapes.
"""
import numpy as np
import gudhi

def extract_entities(roi_array_gray):
    """Extract topological entity elements (grayscale intensity landscape values)."""
    arr = np.asarray(roi_array_gray, dtype=np.float64)
    min_v, max_v = arr.min(), arr.max()
    norm = (arr - min_v) / (max_v - min_v + 1e-8)
    filtration_surface = 1.0 - norm  # Dark clumps enter filtration early as local minima
    return filtration_surface

def extract_relations(filtration_surface):
    """Compute topological persistence relations across connected components (H0) and 1-cycles (H1)."""
    cc = gudhi.CubicalComplex(
        top_dimensional_cells=filtration_surface.ravel(),
        dimensions=filtration_surface.shape
    )
    cc.persistence(homology_coeff_field=2, min_persistence=0.0)
    
    h0_intervals = cc.persistence_intervals_in_dimension(0)
    h1_intervals = cc.persistence_intervals_in_dimension(1)
    return {"H0": h0_intervals, "H1": h1_intervals}

def generate_triples(h_dict):
    """Generate structured topological triples (Birth, Death, Persistence Lifetime)."""
    triples = []
    for h_dim, intervals in h_dict.items():
        for b, d in intervals:
            if np.isfinite(d):
                triples.append((h_dim, float(b), float(d), float(max(d - b, 0.0))))
            else:
                triples.append((h_dim, float(b), 1.0, float(max(1.0 - b, 0.0))))
    return triples
