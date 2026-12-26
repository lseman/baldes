mod common;

#[test]
fn all_scalar_dimensions_participate_in_dominance_and_reconstruction() {
    common::check_dominance::<9>();
}

#[test]
fn general_dimensions_match_independent_dag_path_search() {
    common::check_dag_search::<8>();
}
