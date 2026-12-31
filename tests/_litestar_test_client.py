"""``create_test_client`` with the server's encoders and without Litestar's logging."""

from functools import partial

from litestar.testing import create_test_client as _create_test_client

from lilbee.server.app import TYPE_ENCODERS

create_test_client = partial(_create_test_client, logging_config=None, type_encoders=TYPE_ENCODERS)
