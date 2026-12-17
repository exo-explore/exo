from exo.utils.info_gatherer.info_gatherer import parse_active_rdma_ports

# Trimmed `ibv_devinfo` from a Mac Studio M5 Ultra with RDMA enabled
IBV_DEVINFO = """\
hca_id:	rdma_en2
	transport:			Thunderbolt (100)
	fw_ver:				0.0.0
	phys_port_cnt:			1
		port:	1
			state:			PORT_ACTIVE (4)
			max_mtu:		4096 (5)

hca_id:	rdma_en3
	transport:			Thunderbolt (100)
	phys_port_cnt:			1
		port:	1
			state:			PORT_DOWN (1)

hca_id:	rdma_en13
	transport:			Thunderbolt (100)
	phys_port_cnt:			1
		port:	1
			state:			PORT_ACTIVE (4)
"""


def test_parse_active_rdma_ports_keeps_only_active():
    assert parse_active_rdma_ports(IBV_DEVINFO) == ["rdma_en2", "rdma_en13"]


def test_parse_active_rdma_ports_empty_output():
    assert parse_active_rdma_ports("") == []


def test_parse_active_rdma_ports_ignores_state_before_any_device():
    assert parse_active_rdma_ports("state: PORT_ACTIVE (4)\n") == []
