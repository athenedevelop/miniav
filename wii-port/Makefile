.SUFFIXES:

ifeq ($(strip $(DEVKITPPC)),)
$(error DEVKITPPC is not set. Install devkitPro and export DEVKITPPC.)
endif

include $(DEVKITPPC)/wii_rules

MINIAV_ROOT ?= ..
# make          -> wii-player.dol        (lean)
# make DEBUG=1  -> wii-player-debug.dol  (on-screen timing overlay)
DEBUG ?= 0
ifeq ($(DEBUG),1)
TARGET ?= wii-player-debug
BUILD := build-debug
DEBUG_CFLAGS := -DWII_DEBUG
else
TARGET ?= wii-player
BUILD := build
DEBUG_CFLAGS :=
endif
SOURCES := source $(MINIAV_ROOT)/src
INCLUDES := $(MINIAV_ROOT)/include $(MINIAV_ROOT)/src
LIBS := -lwiiuse -lbte -lfat -lasnd -logc -lm
LIBDIRS := $(PORTLIBS)
CFLAGS = -std=gnu99 -O3 -mmultiple -frename-registers -funroll-loops \
	-fno-common -fomit-frame-pointer -ffunction-sections -fdata-sections \
	-Wall -Wextra $(DEBUG_CFLAGS) $(MACHDEP) $(INCLUDE)
CXXFLAGS = $(CFLAGS)
LDFLAGS = $(MACHDEP) -Wl,--gc-sections -Wl,-Map,$(notdir $@).map

ifneq ($(BUILD),$(notdir $(CURDIR)))

export OUTPUT := $(CURDIR)/$(TARGET)
export VPATH := $(foreach dir,$(SOURCES),$(CURDIR)/$(dir))
export DEPSDIR := $(CURDIR)/$(BUILD)
CFILES := $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.c)))
CPPFILES := $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.cpp)))
sFILES := $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.s)))
SFILES := $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.S)))
OFILES_SOURCES := $(CPPFILES:.cpp=.o) $(CFILES:.c=.o) $(sFILES:.s=.o) $(SFILES:.S=.o)
OFILES := $(OFILES_SOURCES)
export OFILES_SOURCES OFILES
ifeq ($(strip $(CPPFILES)),)
export LD := $(CC)
else
export LD := $(CXX)
endif
export INCLUDE := $(foreach dir,$(INCLUDES),-iquote $(CURDIR)/$(dir)) \
	$(foreach dir,$(LIBDIRS),-I$(dir)/include) \
	-I$(CURDIR)/$(BUILD) -I$(LIBOGC_INC)
export LIBPATHS := $(foreach dir,$(LIBDIRS),-L$(dir)/lib) -L$(LIBOGC_LIB)

.PHONY: $(BUILD) debug clean

$(BUILD):
	@[ -d $@ ] || mkdir -p $@
	@$(MAKE) DEBUG=$(DEBUG) --no-print-directory -C $(BUILD) -f $(CURDIR)/Makefile

debug:
	@$(MAKE) DEBUG=1 build-debug

clean:
	@echo clean ...
	@rm -rf $(BUILD) $(OUTPUT).elf $(OUTPUT).dol

else

DEPENDS := $(OFILES:.o=.d)

$(OUTPUT).dol: $(OUTPUT).elf
$(OUTPUT).elf: $(OFILES)
$(OFILES_SOURCES):

-include $(DEPENDS)

endif
