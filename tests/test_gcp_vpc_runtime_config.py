"""Tests for private-VPC GCP settings in BackendRuntimeConfig (#192)."""

from __future__ import annotations

import pytest

from magnetar.workflow import (
    BackendRuntimeConfig,
    StageSpec,
    WorkflowSpec,
    render_multicontainer_runplz_script,
)


def test_backend_runtime_config_gcp_vpc_options_and_validation() -> None:
    rt = BackendRuntimeConfig.from_dict(
        {
            "backend": "gcp",
            "gcp_project": "lccc-rubinsteyn-vincent-labs",
            "gcp_zone": "us-east1-b",
            "gcp_boot_disk_type": "pd-balanced",
            "gcp_network": "projects/lccc-rubinsteyn-vincent-labs/global/networks/lccc-rubinsteyn-vincent-labs",
            "gcp_subnet": "projects/lccc-rubinsteyn-vincent-labs/regions/us-east1/subnetworks/lccc-rubinsteyn-vincent-labs",
            "gcp_no_address": True,
            "gcp_iap_tunnel": True,
            "gcp_service_account": "nextflow-service-account@lccc-rubinsteyn-vincent-labs.iam.gserviceaccount.com",
            "gcp_scopes": "storage-rw",
            "gcp_spot": True,
            "gcp_fallback_zones": ["us-east1-c", "us-east1-d"],
            "gcp_spot_fallback_to_on_demand": True,
        }
    )
    opts = rt.gcp_options()
    assert opts == {
        "project": "lccc-rubinsteyn-vincent-labs",
        "zone": "us-east1-b",
        "boot_disk_type": "pd-balanced",
        "network": "projects/lccc-rubinsteyn-vincent-labs/global/networks/lccc-rubinsteyn-vincent-labs",
        "subnet": "projects/lccc-rubinsteyn-vincent-labs/regions/us-east1/subnetworks/lccc-rubinsteyn-vincent-labs",
        "service_account": "nextflow-service-account@lccc-rubinsteyn-vincent-labs.iam.gserviceaccount.com",
        "scopes": "storage-rw",
        "no_address": True,
        "iap_tunnel": True,
        "spot": True,
        "spot_fallback_to_on_demand": True,
        "fallback_zones": ("us-east1-c", "us-east1-d"),
    }

    with pytest.raises(ValueError, match="gcp_spot_fallback_to_on_demand requires gcp_spot=True"):
        BackendRuntimeConfig(backend="gcp", gcp_spot=False, gcp_spot_fallback_to_on_demand=True)
    with pytest.raises(ValueError, match="gcp_no_address"):
        BackendRuntimeConfig(backend="gcp", gcp_no_address="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gcp_iap_tunnel"):
        BackendRuntimeConfig(backend="gcp", gcp_iap_tunnel="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gcp_fallback_zones"):
        BackendRuntimeConfig(backend="gcp", gcp_fallback_zones=("",))


def test_build_runplz_script_emits_private_vpc_gcp_config() -> None:
    rt = BackendRuntimeConfig(
        backend="gcp",
        gcp_project="proj",
        gcp_zone="us-east1-b",
        gcp_network="projects/proj/global/networks/vpc",
        gcp_subnet="projects/proj/regions/us-east1/subnetworks/sub",
        gcp_no_address=True,
        gcp_iap_tunnel=True,
        gcp_service_account="runner@proj.iam.gserviceaccount.com",
        gcp_spot=True,
        gcp_fallback_zones=("us-east1-c",),
        gcp_spot_fallback_to_on_demand=True,
    )
    stage = StageSpec(
        stage_id="qc",
        tool="samtools",
        container_image="quay.io/biocontainers/samtools:1.21--h50ea8bc_0",
        shell="samtools --version",
    )
    spec = WorkflowSpec(
        name="magnetar-colo829",
        patient_id="COLO829",
        genome_build="GRCh38",
        output_uri="gs://b/out",
        stages=(stage,),
        runtime=rt,
    )
    script = render_multicontainer_runplz_script(spec)
    compile(script, "magnetar_gcp_vpc.py", "exec")
    assert "no_address=True" in script
    assert "iap_tunnel=True" in script
    assert "spot=True" in script
    assert "spot_fallback_to_on_demand=True" in script
    assert "fallback_zones=('us-east1-c',)" in script
    assert "network='projects/proj/global/networks/vpc'" in script
