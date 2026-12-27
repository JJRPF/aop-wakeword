# SPDX-License-Identifier: MIT
# aop-wakeword: install the wake-word runtime (and the aurora-aopww tool) on an Aurora Mac.
#
#   make install-runtime   the listener, its session service and the udev rule: enough to run a model
#   make install           that and aurora-aopww (with aopww alias), which installs models and makes new ones
#                          (making needs its Python environment: `aurora-aopww setup`)
#
# The listener's second check (see its header) needs numpy and arecord (alsa-utils); without them it is off.
#
# Packages set DESTDIR and PREFIX=/usr. By hand: sudo make install (PREFIX=/usr/local; the udev rule then goes in
# /etc/udev/rules.d, which udev reads, and the user unit in /etc/systemd/user).

PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin
SHAREDIR ?= $(PREFIX)/share/aop-wakeword
LIBDIR ?= $(PREFIX)/lib/aop-wakeword
ifeq ($(PREFIX),/usr)
USERUNITDIR ?= /usr/lib/systemd/user
UDEVRULESDIR ?= /usr/lib/udev/rules.d
else
USERUNITDIR ?= /etc/systemd/user
UDEVRULESDIR ?= /etc/udev/rules.d
endif

all:

check:
	python3 -m py_compile system/aop-wakeword-listen
	python3 -m unittest discover -s tests -t . -q

install-runtime:
	install -Dm755 system/aop-wakeword-listen $(DESTDIR)$(BINDIR)/aop-wakeword-listen
	install -Dm755 system/aop-wake-action $(DESTDIR)$(BINDIR)/aop-wake-action
	sed 's|/usr/bin/aop-wakeword-listen|$(BINDIR)/aop-wakeword-listen|' system/aop-wakeword.service | \
		install -Dm644 /dev/stdin $(DESTDIR)$(USERUNITDIR)/aop-wakeword.service
	install -Dm644 system/70-aop-voicetrigger.rules $(DESTDIR)$(UDEVRULESDIR)/70-aop-voicetrigger.rules
	install -d $(DESTDIR)$(LIBDIR)/aopww
	install -m644 /dev/null $(DESTDIR)$(LIBDIR)/aopww/__init__.py
	install -m644 aopww/engine.py aopww/check.py $(DESTDIR)$(LIBDIR)/aopww/

install: install-runtime
	install -d $(DESTDIR)$(SHAREDIR)/aopww $(DESTDIR)$(SHAREDIR)/bin
	install -m644 aopww/*.py $(DESTDIR)$(SHAREDIR)/aopww/
	install -m755 bin/aurora-aopww $(DESTDIR)$(SHAREDIR)/bin/aurora-aopww
	ln -sf aurora-aopww $(DESTDIR)$(SHAREDIR)/bin/aopww
	install -m755 setup.sh $(DESTDIR)$(SHAREDIR)/setup.sh
	install -m644 README.md $(DESTDIR)$(SHAREDIR)/README.md
	if [ -d models ]; then \
		install -d $(DESTDIR)$(SHAREDIR)/models; \
		for f in models/*.bin models/*.json models/README.md; do \
			if [ -f "$$f" ]; then install -m644 "$$f" $(DESTDIR)$(SHAREDIR)/models/; fi; \
		done; \
	fi
	install -d $(DESTDIR)$(BINDIR)
	ln -sfr $(DESTDIR)$(SHAREDIR)/bin/aurora-aopww $(DESTDIR)$(BINDIR)/aurora-aopww
	ln -sf aurora-aopww $(DESTDIR)$(BINDIR)/aopww

uninstall:
	rm -f $(DESTDIR)$(BINDIR)/aop-wakeword-listen $(DESTDIR)$(BINDIR)/aop-wake-action \
		$(DESTDIR)$(BINDIR)/aurora-aopww $(DESTDIR)$(BINDIR)/aopww \
		$(DESTDIR)$(USERUNITDIR)/aop-wakeword.service $(DESTDIR)$(UDEVRULESDIR)/70-aop-voicetrigger.rules
	rm -rf $(DESTDIR)$(SHAREDIR) $(DESTDIR)$(LIBDIR)

.PHONY: all check install-runtime install uninstall
